"""多角色同轮对话：拼装 OpenAI messages、规范化 agent 列表。"""
from __future__ import annotations

import os
from typing import Any


def normalize_agent_ids(agent_ids: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in agent_ids:
        x = (raw or "").strip()
        if not x or x in seen:
            continue
        seen.add(x)
        out.append(x)
    if not out:
        raise ValueError("至少选择一名角色")
    return out


def _iter_rounds(messages: list[dict[str, Any]]):
    """按存储顺序切分为多轮：每轮一条 user，后跟连续若干条 assistant 和 image。"""
    i = 0
    n = len(messages)
    while i < n:
        if messages[i].get("role") != "user":
            i += 1
            continue
        u = messages[i]
        i += 1
        assistants: list[dict[str, Any]] = []
        images: list[dict[str, Any]] = []
        while i < n and messages[i].get("role") in ("assistant", "image"):
            if messages[i].get("role") == "assistant":
                assistants.append(messages[i])
            else:
                images.append(messages[i])
            i += 1
        yield u, assistants, images


def history_to_collapsed_openai(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """把会话历史压成仅 role=user 的片段，避免「连续多条 assistant」重放进上下文导致 Ollama 卡死/极慢。

    每轮：一条 user（内含该轮用户原话 + 若有多个角色回复则一并列出 + 图片生成记录 + 用户上传的图片）。
    """
    out: list[dict[str, Any]] = []
    for user_msg, assistants, images in _iter_rounds(history):
        u_text = str(user_msg.get("content", "")).strip()
        user_images = user_msg.get("images", [])
        # Build user content — may be multimodal if historical images exist
        if user_images:
            content_parts: list[dict[str, Any]] = [{"type": "text", "text": u_text or "[图片]"}]
            for img_url in user_images:
                content_parts.append({"type": "image_url", "image_url": {"url": img_url}})
            if not assistants and not images:
                out.append({"role": "user", "content": content_parts})
                continue
        elif not assistants and not images:
            out.append({"role": "user", "content": u_text})
            continue

        parts = [u_text, "", "---"]
        if assistants:
            parts.append("【历史：同轮多角色回复】（每位角色一段；你之后发言时应针对具体分歧/补充点回应，勿全员套话雷同）")
            parts.append("")
            for a in assistants:
                name = str(a.get("agent_name") or a.get("agent_id") or "助手")
                parts.append(f"「{name}」")
                parts.append(str(a.get("content", "")).strip())
                parts.append("")
        if images:
            parts.append("【本轮生成了图像】")
            for img in images:
                parts.append(f"提示词: {img.get('content', '')}")
                parts.append(f"图片链接: {img.get('image_url', '')}")
        out.append({"role": "user", "content": "\n".join(parts).strip()})
    return out


def _content_length(content: Any) -> int:
    """Get text length from content, which may be str or multimodal list."""
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        return sum(len(p.get("text", "")) if isinstance(p, dict) and p.get("type") == "text" else 0 for p in content)
    return 0


def truncate_history_messages(messages: list[dict[str, Any]], max_chars: int) -> list[dict[str, Any]]:
    """从末尾保留尽可能多的历史，总字符数不超过 max_chars（防上下文撑爆后极慢/假死）。"""
    if max_chars <= 0 or not messages:
        return messages
    total = sum(_content_length(m.get("content", "")) for m in messages)
    if total <= max_chars:
        return messages
    acc = 0
    start = 0
    for i in range(len(messages) - 1, -1, -1):
        acc += _content_length(messages[i].get("content", ""))
        if acc > max_chars:
            start = i + 1
            break
        start = i
    return messages[start:]


def _multi_party_system_extra(*, is_first_in_round: bool, prior_names: list[str]) -> str:
    """叠在角色 system 后，强化「要读上文、要差异化」。"""
    if is_first_in_round:
        return (
            "\n\n【多人同轮】本轮还有其他角色会在你之后依次发言。"
            "请给出**仅属于你职责与视角**的要点：尽量具体、可检验；"
            "避免泛泛的「建议」「注意」式空话，也避免写出让后续角色只能重复你的话。"
        )
    joined = "、".join(prior_names) if prior_names else "其他角色"
    return (
        f"\n\n【多人同轮·接话】在你之前已发言：{joined}。"
        "你的思维链里必须**详细地**思考**他们的**具体观点**后再给出你的观点；"
        "禁止假装没看见上文。禁止与已发言者使用相同开头套话（如「总的来说」「首先建议你」等）；"
        "若结论相近，必须换**另外的角度思考**来体现差异。"
    )


def build_openai_messages_for_agent(
    agent_id: str,
    history: list[dict[str, Any]],
    pending_user: str,
    same_round_prior: list[tuple[str, str, str]],
    *,
    multi_party: bool = False,
    images: list[str] | None = None,
) -> list[dict[str, Any]]:
    """拼装发给当前角色的 messages。

    1）历史里多轮后会出现「一条 user + 多条 assistant」；按条重放成多条 assistant 仍会触发部分模型卡死，
    故历史统一压成多条 user（每轮一条）。
    2）本轮内先发言的其他角色仍合并进一条 user，不伪造 assistant。
    3）multi_party 时在 system 末尾追加接话/差异化约束。
    4）images 非空时，当前用户消息使用多模态 content 格式。
    """
    from src.oreo.agents_catalog import get_agent

    agent = get_agent(agent_id)
    max_hist = int(os.getenv("OREO_MAX_HISTORY_CHARS", "28000"))
    hist_msgs = history_to_collapsed_openai(history)
    hist_msgs = truncate_history_messages(hist_msgs, max_hist)

    # Build system prompt with skill guides appended
    system_parts = [agent.system_prompt]
    for skill in agent.skills:
        if skill.prompt_guide:
            system_parts.append(f"\n\n## 技能「{skill.name}」指导\n{skill.prompt_guide}")
    system_text = "".join(system_parts)

    if multi_party:
        prior_names_only = [n for _, n, _ in same_round_prior]
        system_text += _multi_party_system_extra(
            is_first_in_round=not same_round_prior,
            prior_names=prior_names_only,
        )

    out: list[dict[str, Any]] = [{"role": "system", "content": system_text}]
    out.extend(hist_msgs)

    def _make_user_content(text: str) -> Any:
        """Build user content — multimodal if images are provided."""
        if not images:
            return text
        parts: list[dict[str, Any]] = [{"type": "text", "text": text}]
        for url in images:
            parts.append({"type": "image_url", "image_url": {"url": url}})
        return parts

    if not same_round_prior:
        out.append({"role": "user", "content": _make_user_content(pending_user)})
        return out

    lines = [
        pending_user.strip(),
        "",
        "---",
        "【本轮·已发言角色全文】（你需要详细思考他们的观点，尽量和对方互动，你可以选择和其中的一方或多方互动，但是不要搞错身份，不要让他们觉得无聊；勿用与对方相同的段落骨架复述）",
        "",
    ]
    for _prev_id, prev_name, prev_text in same_round_prior:
        lines.append(f"「{prev_name}」")
        lines.append(prev_text.strip())
        lines.append("")
    lines.append("---")
    lines.append(
        "请现在**只输出你本条回复**：你从你自己的身份出发，考虑对方的身份，给出你的观点。"
    )
    combined = "\n".join(lines).strip()
    out.append({"role": "user", "content": _make_user_content(combined)})
    return out
