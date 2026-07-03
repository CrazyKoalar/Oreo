import json
import logging
import os
import queue
import random
import re
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Iterator

from dotenv import load_dotenv
from fastapi import Body, Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

load_dotenv()

_logger = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parents[2]
_STATIC = _ROOT / "static"

_bearer = HTTPBearer(auto_error=False)


def _require_access(creds: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> str:
    from src.oreo.auth_access import verify_access_token

    if not creds or not creds.credentials:
        raise HTTPException(status_code=401, detail="需要登录")
    sub = verify_access_token(creds.credentials)
    if not sub:
        raise HTTPException(status_code=401, detail="登录已失效，请重新登录")
    return sub


_comfy_controller = None


@asynccontextmanager
async def _lifespan(app: FastAPI):
    global _comfy_controller

    from src.oreo.comfy.config import AppConfig
    from src.oreo.comfy.comfy_client import ComfyClient
    from src.oreo.comfy.workflow_manager import WorkflowManager
    from src.oreo.comfy.image_store import ImageStore
    from src.oreo.comfy.controller import ComfyController

    config_path = os.getenv("OREO_COMFY_CONFIG", "config.yaml")
    config = AppConfig.from_yaml(config_path)
    comfy_base_url = os.getenv("OREO_COMFY_BASE_URL", config.comfyui.base_url)
    client = ComfyClient(base_url=comfy_base_url, timeout=config.comfyui.timeout)
    wm = WorkflowManager(config)
    store = ImageStore(
        output_dir=os.getenv("OREO_OUTPUT_DIR", config.output.dir),
        max_history=config.output.max_history,
    )
    _comfy_controller = ComfyController(config, client, wm, store)

    connected = await client.check_health()
    if connected:
        _logger.info(f"ComfyUI connected at {comfy_base_url}")
    else:
        _logger.warning(f"ComfyUI NOT reachable at {comfy_base_url}")

    yield

    _comfy_controller = None


app = FastAPI(title="Oreo", lifespan=_lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("OREO_CORS_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if _STATIC.is_dir():
    app.mount("/static", StaticFiles(directory=str(_STATIC)), name="static")


class LoginBody(BaseModel):
    """预留：后续可扩展为邮箱、微信临时票据等字段。"""
    identity: str = Field(..., min_length=1, max_length=256)


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class CreateSessionBody(BaseModel):
    title: str | None = Field(default=None, max_length=200)


class _AgentIdsMixin(BaseModel):
    agent_ids: list[str] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _normalize_agent_ids(self) -> "_AgentIdsMixin":
        from src.oreo.multi_agent_chat import normalize_agent_ids

        self.agent_ids = normalize_agent_ids(list(self.agent_ids))
        return self


class StreamChatBody(_AgentIdsMixin):
    session_id: str = Field(..., min_length=1, max_length=128)
    message: str = Field(..., min_length=0, max_length=32000)
    agent_model_ids: dict[str, str] = Field(..., min_length=1)
    images: list[str] = Field(default_factory=list)


class MultiChatBody(_AgentIdsMixin):
    session_id: str = Field(..., min_length=1, max_length=128)
    message: str = Field(..., min_length=0, max_length=32000)
    agent_model_ids: dict[str, str] = Field(..., min_length=1)
    images: list[str] = Field(default_factory=list)


class MultiChatReplyItem(BaseModel):
    agent_id: str
    agent_name: str
    content: str


class MultiChatResponse(BaseModel):
    replies: list[MultiChatReplyItem]


def _ensure_agents_exist(agent_ids: list[str]) -> None:
    from src.oreo.agents_catalog import get_agent

    for aid in agent_ids:
        try:
            get_agent(aid)
        except KeyError:
            raise HTTPException(status_code=400, detail=f"未知角色: {aid}") from None


def _ensure_model_exists(model_id: str | None) -> None:
    from src.oreo.models_catalog import get_model

    try:
        preset = get_model(model_id)
    except KeyError:
        raise HTTPException(status_code=400, detail=f"未知模型: {model_id}") from None
    if not preset.configured:
        raise HTTPException(status_code=400, detail=f"模型「{preset.name}」未配置 API Key")


def _ensure_agent_models_exist(agent_ids: list[str], agent_model_ids: dict[str, str]) -> None:
    for aid in agent_ids:
        model_id = agent_model_ids.get(aid)
        if not model_id:
            raise HTTPException(status_code=400, detail=f"角色 {aid} 未选择模型")
        _ensure_model_exists(model_id)


def _save_uploaded_images(images: list[str]) -> list[str]:
    """Decode base64 data URLs, write to outputs/, return accessible URLs."""
    import base64
    import uuid
    from pathlib import Path

    out_dir = Path(os.getenv("OREO_OUTPUT_DIR", "outputs"))
    out_dir.mkdir(parents=True, exist_ok=True)
    urls: list[str] = []
    for img in images:
        # Parse data URL: data:image/png;base64,<data>
        header, b64 = img.split(",", 1) if "," in img else ("", img)
        ext = "png"
        if "image/jpeg" in header or "image/jpg" in header:
            ext = "jpg"
        elif "image/webp" in header:
            ext = "webp"
        elif "image/gif" in header:
            ext = "gif"
        fname = f"upload_{uuid.uuid4().hex}.{ext}"
        fpath = out_dir / fname
        fpath.write_bytes(base64.b64decode(b64))
        urls.append(f"/api/comfy/images/{fname}")
    return urls


def _extract_image_requests(text: str) -> list[dict]:
    """Parse LLM response text for ALL [IMAGE]...[/IMAGE] tags."""
    prompts = re.findall(r'\[IMAGE\]\s*(.*?)\s*\[/IMAGE\]', text, re.DOTALL | re.IGNORECASE)
    results: list[dict] = []
    for p in prompts:
        prompt = p.strip().strip('"').strip("'")
        if prompt:
            results.append({"prompt": prompt})
    return results


def _strip_image_tags(text: str) -> str:
    """Remove [IMAGE]...[/IMAGE] tags from display text."""
    return re.sub(r'\[IMAGE\].*?\[/IMAGE\]', '', text, flags=re.DOTALL | re.IGNORECASE).strip()


def _stream_session_multi_events(
    session_id: str,
    user_message: str,
    agent_ids: list[str],
    agent_model_ids: dict[str, str],
    images: list[str] | None = None,
) -> Iterator[str]:
    from openai import APIConnectionError, BadRequestError, NotFoundError

    from src.oreo.agents_catalog import get_agent, get_agent_skill
    from src.oreo.chat_llm import chat_completion_stream, chat_model_name
    from src.oreo.multi_agent_chat import build_openai_messages_for_agent
    from src.oreo.sessions import sessions_store

    snap = sessions_store.get(session_id)
    if not snap:
        yield f"data: {json.dumps({'type': 'error', 'detail': '会话不存在'}, ensure_ascii=False)}\n\n"
        return

    history = [dict(m) for m in snap.messages]
    order = list(agent_ids)
    random.shuffle(order)
    multi_party = len(order) > 1
    yield f"data: {json.dumps({'type': 'order', 'agent_ids': order}, ensure_ascii=False)}\n\n"

    round_done: list[tuple[str, str, str]] = []
    collected_images: list[dict] = []

    for aid in order:
        agent_model_id = agent_model_ids[aid]
        try:
            ag = get_agent(aid)
        except KeyError:
            yield f"data: {json.dumps({'type': 'error', 'detail': f'未知角色: {aid}'}, ensure_ascii=False)}\n\n"
            return

        yield f"data: {json.dumps({'type': 'agent_begin', 'agent_id': ag.id, 'agent_name': ag.name}, ensure_ascii=False)}\n\n"
        openai_messages = build_openai_messages_for_agent(
            aid, history, user_message, round_done, multi_party=multi_party, images=images
        )
        parts: list[str] = []

        try:
            for token in chat_completion_stream(openai_messages, model_id=agent_model_id):
                parts.append(token)
                yield f"data: {json.dumps({'type': 'token', 'text': token}, ensure_ascii=False)}\n\n"
        except BadRequestError as e:
            err_str = str(e)
            if "image_url" in err_str.lower():
                yield f"data: {json.dumps({'type': 'error', 'detail': '当前模型不支持图片识别，请换用支持视觉（Vision）的模型（如 gpt-4o、llava、qwen2-vl、gemma3-vision 等）'}, ensure_ascii=False)}\n\n"
            else:
                yield f"data: {json.dumps({'type': 'error', 'detail': err_str}, ensure_ascii=False)}\n\n"
            return
        except NotFoundError:
            model_name = chat_model_name(agent_model_id)
            yield f"data: {json.dumps({'type': 'error', 'detail': f'模型服务未找到模型「{model_name}」'}, ensure_ascii=False)}\n\n"
            return
        except APIConnectionError as e:
            yield f"data: {json.dumps({'type': 'error', 'detail': f'无法连接 Ollama: {e}'}, ensure_ascii=False)}\n\n"
            return
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'detail': str(e)}, ensure_ascii=False)}\n\n"
            return

        text = "".join(parts)
        round_done.append((ag.id, ag.name, text))
        yield f"data: {json.dumps({'type': 'agent_end'}, ensure_ascii=False)}\n\n"

        # ── Check for image generation requests (supports multiple [IMAGE] tags) ──
        img_skill = get_agent_skill(aid, "image_generation")
        image_reqs = _extract_image_requests(text) if img_skill else []
        # Enforce max_per_round
        if image_reqs and img_skill and len(image_reqs) > img_skill.max_per_round:
            image_reqs = image_reqs[:img_skill.max_per_round]
        if image_reqs and _comfy_controller is not None:
            for image_req in image_reqs:
                pq: queue.Queue = queue.Queue()
                img_thread = _comfy_controller.generate_in_thread(
                    prompt=image_req["prompt"],
                    progress_queue=pq,
                )

                while True:
                    try:
                        update = pq.get(timeout=0.1)
                    except queue.Empty:
                        if not img_thread.is_alive():
                            break
                        continue

                    etype = update.get("type", "")
                    if etype == "generating":
                        yield f"data: {json.dumps({'type': 'image_generating', 'generation_id': update['generation_id'], 'prompt': update['prompt']}, ensure_ascii=False)}\n\n"
                    elif etype == "progress":
                        yield f"data: {json.dumps({'type': 'image_progress', 'generation_id': update['generation_id'], 'node': update.get('node', ''), 'value': update.get('value', 0), 'max': update.get('max', 100)}, ensure_ascii=False)}\n\n"
                    elif etype == "completed":
                        yield f"data: {json.dumps({'type': 'image_completed', 'generation_id': update['generation_id'], 'image_url': update['image_url'], 'filename': update['filename']}, ensure_ascii=False)}\n\n"
                        collected_images.append(update)
                    elif etype == "error":
                        yield f"data: {json.dumps({'type': 'image_error', 'generation_id': update.get('generation_id', ''), 'error': update['error']}, ensure_ascii=False)}\n\n"
                        break

    sessions_store.append_round(
        session_id, user_message, round_done,
        image_results=collected_images,
        images=images,
    )
    yield f"data: {json.dumps({'type': 'done'})}\n\n"


def _run_multi_chat_sync(
    session_id: str,
    user_message: str,
    agent_ids: list[str],
    agent_model_ids: dict[str, str],
    images: list[str] | None = None,
) -> list[MultiChatReplyItem]:
    from openai import APIConnectionError, BadRequestError, NotFoundError

    from src.oreo.agents_catalog import get_agent
    from src.oreo.chat_llm import chat_completion_once, chat_model_name
    from src.oreo.multi_agent_chat import build_openai_messages_for_agent
    from src.oreo.sessions import sessions_store

    snap = sessions_store.get(session_id)
    if not snap:
        raise HTTPException(status_code=404, detail="会话不存在")

    history = [dict(m) for m in snap.messages]
    order = list(agent_ids)
    random.shuffle(order)
    multi_party = len(order) > 1
    round_done: list[tuple[str, str, str]] = []

    for aid in order:
        agent_model_id = agent_model_ids[aid]
        ag = get_agent(aid)
        openai_messages = build_openai_messages_for_agent(
            aid, history, user_message, round_done, multi_party=multi_party, images=images
        )
        try:
            completion = chat_completion_once(openai_messages, model_id=agent_model_id)
            text = completion.choices[0].message.content or ""
        except BadRequestError as e:
            err_str = str(e)
            if "image_url" in err_str.lower():
                raise HTTPException(
                    status_code=400,
                    detail="当前模型不支持图片识别，请换用支持视觉（Vision）的模型（如 gpt-4o、llava、qwen2-vl、gemma3-vision 等）",
                ) from None
            raise HTTPException(status_code=400, detail=err_str) from None
        except NotFoundError:
            model_name = chat_model_name(agent_model_id)
            raise HTTPException(
                status_code=502,
                detail=(
                    f"模型服务未找到模型「{model_name}」。如果使用 Ollama，请确认已 pull；"
                    "如果使用 OpenAI，请确认 API Key 与模型名正确。"
                ),
            ) from None
        except APIConnectionError as e:
            raise HTTPException(
                status_code=502,
                detail="无法连接宿主机 Ollama。请确认本机已运行 ollama serve。" + f" 原始错误：{e}",
            ) from e
        round_done.append((ag.id, ag.name, text))

    sessions_store.append_round(session_id, user_message, round_done, images=images)
    return [MultiChatReplyItem(agent_id=a, agent_name=n, content=c) for a, n, c in round_done]


@app.get("/")
def read_root():
    return {
        "service": "Oreo",
        "login": "/login",
        "docs": "/docs",
        "chat_ui": "/app",
        "agents": "/api/agents",
        "models": "/api/models",
        "sessions": "/api/sessions",
        "chat_stream": "POST /api/chat/stream",
        "auth_login": "POST /api/auth/login",
    }


@app.get("/login")
def login_page():
    path = _STATIC / "login.html"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Login page not installed")
    return FileResponse(path)


@app.get("/app")
def chat_ui():
    index = _STATIC / "index.html"
    if not index.is_file():
        raise HTTPException(status_code=404, detail="Chat UI not installed")
    return FileResponse(index)


@app.get("/favicon.ico")
def favicon():
    from fastapi.responses import Response

    return Response(status_code=204)


@app.post("/api/auth/login", response_model=LoginResponse)
def api_auth_login(body: LoginBody):
    from src.oreo.auth_access import issue_access_token

    token = issue_access_token(body.identity)
    if not token:
        raise HTTPException(status_code=401, detail="登录失败，请检查后重试。")
    return LoginResponse(access_token=token)


@app.get("/api/auth/me")
def api_auth_me(subject: str = Depends(_require_access)):
    return {"identity": subject}


@app.get("/api/agents", dependencies=[Depends(_require_access)])
def api_list_agents():
    from src.oreo.agents_catalog import list_agents

    return {"agents": list_agents()}


class CustomModelBody(BaseModel):
    name: str = Field(..., min_length=1, max_length=128)
    provider: str = Field(default="openai", max_length=64)
    model: str = Field(..., min_length=1, max_length=256)
    base_url: str = Field(..., min_length=1, max_length=512)
    api_key: str = Field(default="", max_length=512)


@app.get("/api/models", dependencies=[Depends(_require_access)])
def api_list_models():
    from src.oreo.models_catalog import default_model_id, list_models

    return {"models": list_models(), "default_model_id": default_model_id()}


@app.get("/api/models/custom", dependencies=[Depends(_require_access)])
def api_list_custom_models():
    from src.oreo.models_catalog import list_custom_models

    return {
        "models": [
            {
                "id": m.id,
                "name": m.name,
                "provider": m.provider,
                "model": m.model,
                "base_url": m.base_url,
                "api_key": m.api_key_default or "",
                "configured": m.configured,
            }
            for m in list_custom_models()
        ]
    }


@app.post("/api/models/custom", dependencies=[Depends(_require_access)])
def api_add_custom_model(body: CustomModelBody):
    from src.oreo.models_catalog import add_custom_model

    preset = add_custom_model(
        name=body.name,
        provider=body.provider,
        model=body.model,
        base_url=body.base_url,
        api_key=body.api_key,
    )
    return {
        "id": preset.id,
        "name": preset.name,
        "provider": preset.provider,
        "model": preset.model,
        "base_url": preset.base_url,
        "configured": preset.configured,
    }


@app.put("/api/models/custom/{model_id}", dependencies=[Depends(_require_access)])
def api_update_custom_model(model_id: str, body: CustomModelBody):
    from src.oreo.models_catalog import update_custom_model

    preset = update_custom_model(
        model_id=model_id,
        name=body.name,
        provider=body.provider,
        model=body.model,
        base_url=body.base_url,
        api_key=body.api_key,
    )
    if preset is None:
        raise HTTPException(status_code=404, detail="自定义模型不存在")
    return {
        "id": preset.id,
        "name": preset.name,
        "provider": preset.provider,
        "model": preset.model,
        "base_url": preset.base_url,
        "configured": preset.configured,
    }


@app.delete("/api/models/custom/{model_id}", dependencies=[Depends(_require_access)])
def api_delete_custom_model(model_id: str):
    from src.oreo.models_catalog import delete_custom_model

    if not delete_custom_model(model_id):
        raise HTTPException(status_code=404, detail="自定义模型不存在")
    return {"ok": True}


@app.get("/api/sessions", dependencies=[Depends(_require_access)])
def api_list_sessions():
    from src.oreo.sessions import sessions_store

    return {"sessions": sessions_store.list_summaries()}


@app.post("/api/sessions", dependencies=[Depends(_require_access)])
def api_create_session(body: CreateSessionBody):
    from src.oreo.sessions import sessions_store

    sess = sessions_store.create(title=body.title)
    return {
        "id": sess.id,
        "title": sess.title,
        "created_at": sess.created_at,
        "updated_at": sess.updated_at,
        "messages": sess.messages,
    }


@app.get("/api/sessions/{session_id}", dependencies=[Depends(_require_access)])
def api_get_session(session_id: str):
    from src.oreo.sessions import sessions_store

    sess = sessions_store.get(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="会话不存在")
    return {
        "id": sess.id,
        "title": sess.title,
        "created_at": sess.created_at,
        "updated_at": sess.updated_at,
        "messages": sess.messages,
    }


@app.delete("/api/sessions/{session_id}", dependencies=[Depends(_require_access)])
def api_delete_session(session_id: str):
    from src.oreo.sessions import sessions_store

    if not sessions_store.delete(session_id):
        raise HTTPException(status_code=404, detail="会话不存在")
    return {"ok": True}


@app.post("/api/chat/stream", dependencies=[Depends(_require_access)])
def api_chat_stream(body: StreamChatBody):
    _ensure_agents_exist(body.agent_ids)
    _ensure_agent_models_exist(body.agent_ids, body.agent_model_ids)
    if not body.message.strip() and not body.images:
        raise HTTPException(status_code=400, detail="消息或图片不能同时为空")
    return StreamingResponse(
        _stream_session_multi_events(body.session_id, body.message, body.agent_ids, body.agent_model_ids, images=body.images or None),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/chat", response_model=MultiChatResponse, dependencies=[Depends(_require_access)])
def api_chat(body: MultiChatBody):
    _ensure_agents_exist(body.agent_ids)
    _ensure_agent_models_exist(body.agent_ids, body.agent_model_ids)
    replies = _run_multi_chat_sync(body.session_id, body.message, body.agent_ids, body.agent_model_ids, images=body.images or None)
    return MultiChatResponse(replies=replies)


@app.get("/chat_test/{message}", dependencies=[Depends(_require_access)])
def chat_test_endpoint(message: str):
    from src.oreo.chat_llm import chat_completion_once, chat_model_name
    from src.oreo.multi_agent_chat import build_openai_messages_for_agent
    from openai import APIConnectionError, NotFoundError

    msgs = build_openai_messages_for_agent("oreo", [], message, [])
    try:
        completion = chat_completion_once(msgs)
        reply = completion.choices[0].message.content or ""
    except NotFoundError:
        raise HTTPException(
            status_code=502,
            detail=f"模型服务未找到模型「{chat_model_name()}」。",
        ) from None
    except APIConnectionError as e:
        raise HTTPException(status_code=502, detail=f"无法连接 Ollama: {e}") from e
    return {"response": reply}


# ── ComfyUI image generation routes ──────────────────────────────────

_OUTPUT_DIR = Path(os.getenv("OREO_OUTPUT_DIR", "outputs"))


@app.get("/api/comfy/images/{filename}")
async def serve_comfy_image(filename: str):
    file_path = _OUTPUT_DIR / filename
    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(str(file_path))


@app.get("/api/comfy/health")
async def comfy_health():
    if _comfy_controller is None:
        return {"status": "not_initialized"}
    connected = await _comfy_controller.client.check_health()
    return {
        "status": "connected" if connected else "disconnected",
        "base_url": _comfy_controller.client.base_url,
    }


@app.post("/api/comfy/generate", dependencies=[Depends(_require_access)])
def api_comfy_generate_direct(
    prompt: str = Body(..., embed=True),
    negative_prompt: str = Body("", embed=True),
):
    """Direct image generation bypassing LLM. Returns SSE progress stream."""
    if _comfy_controller is None:
        raise HTTPException(status_code=503, detail="ComfyUI not initialized")

    def _stream_direct():
        pq: queue.Queue = queue.Queue()
        img_thread = _comfy_controller.generate_in_thread(
            prompt=prompt,
            progress_queue=pq,
            negative_prompt=negative_prompt,
        )

        while True:
            try:
                update = pq.get(timeout=0.1)
            except queue.Empty:
                if not img_thread.is_alive():
                    break
                continue

            etype = update.get("type", "")
            if etype == "generating":
                yield f"data: {json.dumps({'type': 'image_generating', 'generation_id': update['generation_id'], 'prompt': update['prompt']}, ensure_ascii=False)}\n\n"
            elif etype == "progress":
                yield f"data: {json.dumps({'type': 'image_progress', 'generation_id': update['generation_id'], 'node': update.get('node', ''), 'value': update.get('value', 0), 'max': update.get('max', 100)}, ensure_ascii=False)}\n\n"
            elif etype == "completed":
                yield f"data: {json.dumps({'type': 'image_completed', 'generation_id': update['generation_id'], 'image_url': update['image_url'], 'filename': update['filename']}, ensure_ascii=False)}\n\n"
                yield f"data: {json.dumps({'type': 'done'})}\n\n"
                return
            elif etype == "error":
                yield f"data: {json.dumps({'type': 'image_error', 'generation_id': update.get('generation_id', ''), 'error': update['error']}, ensure_ascii=False)}\n\n"
                yield f"data: {json.dumps({'type': 'done'})}\n\n"
                return

    return StreamingResponse(
        _stream_direct(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/sumsituation", dependencies=[Depends(_require_access)])
async def api_sumsituation(
    session_id: str = Body(..., embed=True),
    model_id: str | None = Body(None, embed=True),
):
    """Summarize chat history into an image prompt, then generate via ComfyUI. SSE progress stream."""
    if _comfy_controller is None:
        raise HTTPException(status_code=503, detail="ComfyUI not initialized")

    from src.oreo.chat_llm import chat_completion_once
    from src.oreo.sessions import sessions_store

    s = sessions_store.get(session_id)
    if not s:
        raise HTTPException(status_code=404, detail="Session not found")

    # Build conversation text from history
    lines: list[str] = []
    for m in s.messages:
        role = m.get("role", "")
        content = m.get("content", "")
        if role == "user":
            lines.append(f"用户: {content}")
        elif role == "assistant":
            name = m.get("agent_name", "助手")
            lines.append(f"{name}: {content}")
    conversation = "\n".join(lines)

    if not conversation.strip():
        raise HTTPException(status_code=400, detail="No conversation to summarize")

    # Ask LLM to extract scene → image prompt
    user_message = (
        "根据以下对话内容，提取场景、人物外貌、动作姿态、环境氛围，生成一段详细的英文图片提示词。\n\n"
        "提示词必须按照以下结构写：\n"
        "1. 开头：photorealistic, ultra realistic 8k photograph, 镜头角度\n"
        "2. 主体描述：年龄、外貌、头发、眼睛、表情、妆容等所有细节\n"
        "3. 身材描述：体型、胸部、腰部、臀部等\n"
        "4. 服装/配饰：如有\n"
        "5. 姿态/动作：详细描述姿势和动作\n"
        "6. 解剖准确性：perfect realistic human anatomy, flawless limb structure, correct number of limbs, detailed realistic hands with five fingers, no deformities, no extra limbs, highly accurate body proportions\n"
        "7. 环境/光照：详细描述场景和光线\n"
        "8. 结尾固定照抄：hyperrealistic skin pores, subsurface scattering, realistic hair, photorealistic, national geographic level detail, 8k photography, sharp focus, masterpiece, best quality, ultra-detailed\n\n"
        "只输出提示词本身，不要任何解释或前缀。\n\n"
        f"{conversation}"
    )

    # Run everything in a background thread so SSE can start immediately.
    # Session saving happens in the thread, so it survives page refresh / disconnect.
    pq: queue.Queue = queue.Queue()

    def _run_summarize_and_generate():
        image_prompt = ""
        try:
            pq.put({"type": "summarizing"})
            resp = chat_completion_once([
                {"role": "user", "content": user_message},
            ], model_id=model_id)
            image_prompt = resp.choices[0].message.content.strip()
            if not image_prompt:
                pq.put({"type": "error", "error": "LLM returned empty prompt"})
                return
            pq.put({"type": "summarized_prompt", "prompt": image_prompt})
        except Exception as e:
            pq.put({"type": "error", "error": f"LLM summarization failed: {e}"})
            return

        try:
            result = _comfy_controller.generate_image(image_prompt, pq)
            # Save to session in the background thread — survives SSE disconnect
            sessions_store.append_round(
                session_id, "/sumsituation", [],
                image_results=[{
                    "prompt": image_prompt,
                    "image_url": result["image_url"],
                    "filename": result["filename"],
                    "generation_id": result["generation_id"],
                }],
            )
        except Exception:
            pass  # Error already posted in _generate via queue

    t = threading.Thread(target=_run_summarize_and_generate, daemon=True)
    t.start()

    def _stream_sumsituation():
        while True:
            try:
                update = pq.get(timeout=0.1)
            except queue.Empty:
                if not t.is_alive():
                    break
                continue

            etype = update.get("type", "")
            if etype == "summarizing":
                yield f"data: {json.dumps({'type': 'summarizing'}, ensure_ascii=False)}\n\n"
            elif etype == "summarized_prompt":
                yield f"data: {json.dumps({'type': 'summarized_prompt', 'prompt': update['prompt']}, ensure_ascii=False)}\n\n"
            elif etype == "generating":
                yield f"data: {json.dumps({'type': 'image_generating', 'generation_id': update['generation_id'], 'prompt': update['prompt']}, ensure_ascii=False)}\n\n"
            elif etype == "progress":
                yield f"data: {json.dumps({'type': 'image_progress', 'generation_id': update['generation_id'], 'node': update.get('node', ''), 'value': update.get('value', 0), 'max': update.get('max', 100)}, ensure_ascii=False)}\n\n"
            elif etype == "completed":
                yield f"data: {json.dumps({'type': 'image_completed', 'generation_id': update['generation_id'], 'image_url': update['image_url'], 'filename': update['filename']}, ensure_ascii=False)}\n\n"
                yield f"data: {json.dumps({'type': 'done'})}\n\n"
                return
            elif etype == "error":
                yield f"data: {json.dumps({'type': 'image_error', 'generation_id': update.get('generation_id', ''), 'error': update['error']}, ensure_ascii=False)}\n\n"
                yield f"data: {json.dumps({'type': 'done'})}\n\n"
                return

    return StreamingResponse(
        _stream_sumsituation(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def run_server(host: str | None = None, port: int | None = None):
    import uvicorn

    bind_host = host or os.getenv("OREO_BIND_HOST", "127.0.0.1")
    bind_port = port if port is not None else int(os.getenv("OREO_BIND_PORT", "8000"))
    uvicorn.run(app, host=bind_host, port=bind_port)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.getenv("OREO_BIND_HOST", "127.0.0.1"), port=int(os.getenv("OREO_BIND_PORT", "8000")))
