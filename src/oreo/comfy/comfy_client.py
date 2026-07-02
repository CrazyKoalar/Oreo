import asyncio
import json
import uuid
from typing import AsyncIterator, Optional

import aiohttp
import websockets


class ComfyClient:
    """Async client for the ComfyUI REST + WebSocket API."""

    def __init__(self, base_url: str, timeout: int = 120):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    # ── REST endpoints ──────────────────────────────────────────────

    async def check_health(self) -> bool:
        """Verify the ComfyUI server is reachable."""
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(
                    f"{self.base_url}/", timeout=aiohttp.ClientTimeout(total=5)
                ) as resp:
                    return resp.status == 200
        except Exception:
            return False

    async def queue_prompt(self, workflow: dict) -> str:
        """Submit a workflow to ComfyUI. Returns the prompt_id."""
        payload = {
            "prompt": workflow,
            "client_id": str(uuid.uuid4()),
        }
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{self.base_url}/prompt",
                json=payload,
                timeout=aiohttp.ClientTimeout(total=30),
            ) as resp:
                if resp.status != 200:
                    text = await resp.text()
                    raise RuntimeError(f"ComfyUI /prompt returned {resp.status}: {text}")
                data = await resp.json()
                prompt_id = data.get("prompt_id")
                if not prompt_id:
                    raise RuntimeError(f"No prompt_id in response: {data}")
                return prompt_id

    async def get_history(self, prompt_id: str) -> dict:
        """Get execution history for a prompt."""
        async with aiohttp.ClientSession() as session:
            async with session.get(
                f"{self.base_url}/history/{prompt_id}",
                timeout=aiohttp.ClientTimeout(total=10),
            ) as resp:
                if resp.status != 200:
                    text = await resp.text()
                    raise RuntimeError(
                        f"ComfyUI /history/{prompt_id} returned {resp.status}: {text}"
                    )
                return await resp.json()

    async def get_image(
        self, filename: str, subfolder: str = "", img_type: str = "output"
    ) -> bytes:
        """Download a generated image from ComfyUI."""
        params = {"filename": filename, "subfolder": subfolder, "type": img_type}
        async with aiohttp.ClientSession() as session:
            async with session.get(
                f"{self.base_url}/view",
                params=params,
                timeout=aiohttp.ClientTimeout(total=60),
            ) as resp:
                if resp.status != 200:
                    text = await resp.text()
                    raise RuntimeError(
                        f"ComfyUI /view returned {resp.status}: {text}"
                    )
                return await resp.read()

    async def get_queue(self) -> dict:
        """Get current queue state (used for polling fallback)."""
        async with aiohttp.ClientSession() as session:
            async with session.get(
                f"{self.base_url}/queue",
                timeout=aiohttp.ClientTimeout(total=10),
            ) as resp:
                if resp.status != 200:
                    return {}
                return await resp.json()

    async def interrupt(self) -> None:
        """Cancel the current execution."""
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{self.base_url}/interrupt",
                timeout=aiohttp.ClientTimeout(total=10),
            ) as resp:
                pass

    async def upload_image(
        self, filepath: str, overwrite: bool = True
    ) -> str:
        """Upload an image to ComfyUI. Returns the server-side filename."""
        import os

        filename = os.path.basename(filepath)
        data = aiohttp.FormData()
        data.add_field(
            "image",
            open(filepath, "rb"),
            filename=filename,
            content_type="image/png",
        )
        data.add_field("overwrite", str(overwrite).lower())

        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{self.base_url}/upload/image",
                data=data,
                timeout=aiohttp.ClientTimeout(total=30),
            ) as resp:
                if resp.status != 200:
                    text = await resp.text()
                    raise RuntimeError(
                        f"ComfyUI /upload/image returned {resp.status}: {text}"
                    )
                result = await resp.json()
                return result.get("name", filename)

    async def free_memory(
        self, unload_models: bool = True, free_memory: bool = True
    ) -> None:
        """Free VRAM via the /free endpoint (if available)."""
        payload = {
            "unload_models": unload_models,
            "free_memory": free_memory,
        }
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.base_url}/free",
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=10),
                ) as resp:
                    pass
        except Exception:
            pass

    # ── WebSocket connection ────────────────────────────────────────

    def get_ws_url(self, client_id: str = "") -> str:
        """Build the WebSocket URL for ComfyUI."""
        if not client_id:
            client_id = str(uuid.uuid4())
        url = f"{self.base_url}/ws?clientId={client_id}"
        return url.replace("http://", "ws://").replace("https://", "wss://")

    async def listen_progress(
        self, ws, prompt_id: str
    ) -> AsyncIterator[dict]:
        """Listen to ComfyUI WebSocket messages for a given prompt_id.

        The WebSocket should already be connected before calling this.

        Yields structured dicts:
          {"type": "progress", "data": {"node": str, "value": int, "max": int}}
          {"type": "executing", "data": {"node": str}}
          {"type": "executed", "data": {"node": str, "output": dict}}
          {"type": "execution_complete", "data": {"prompt_id": str}}
          {"type": "error", "data": {"message": str}}
        """
        try:
            async for raw_msg in ws:
                msg = json.loads(raw_msg)
                msg_type = msg.get("type", "")

                if msg_type == "progress":
                    data = msg.get("data", {})
                    yield {
                        "type": "progress",
                        "data": {
                            "node": data.get("node", ""),
                            "value": data.get("value", 0),
                            "max": data.get("max", 0),
                        },
                    }

                elif msg_type == "executing":
                    data = msg.get("data", {})
                    node = data.get("node")
                    if node is None:
                        yield {
                            "type": "execution_complete",
                            "data": {"prompt_id": data.get("prompt_id", prompt_id)},
                        }
                        return
                    else:
                        yield {
                            "type": "executing",
                            "data": {"node": node},
                        }

                elif msg_type == "executed":
                    data = msg.get("data", {})
                    yield {
                        "type": "executed",
                        "data": {
                            "node": data.get("node", ""),
                            "output": data.get("output", {}),
                            "prompt_id": data.get("prompt_id", prompt_id),
                        },
                    }

                elif msg_type == "execution_error":
                    data = msg.get("data", {})
                    yield {
                        "type": "error",
                        "data": {
                            "message": data.get(
                                "exception_message", "Unknown execution error"
                            )
                        },
                    }
                    return

                elif msg_type == "execution_start":
                    data = msg.get("data", {})
                    yield {
                        "type": "execution_start",
                        "data": {"prompt_id": data.get("prompt_id", prompt_id)},
                    }
        except websockets.exceptions.ConnectionClosed:
            yield {
                "type": "error",
                "data": {"message": "WebSocket connection to ComfyUI closed unexpectedly"},
            }

    # ── High-level helper ───────────────────────────────────────────

    async def poll_until_done(
        self, prompt_id: str, poll_interval: float = 0.5, timeout: float = 120
    ) -> list[dict]:
        """Poll /history until the prompt execution completes. Returns output image info list."""
        import time as _time
        deadline = _time.time() + timeout
        iteration = 0
        while True:
            iteration += 1
            print(f"[POLL #{iteration}] Checking history for {prompt_id}", flush=True)
            history = await self.get_history(prompt_id)
            print(f"[POLL #{iteration}] Got history, keys={list(history.keys())}", flush=True)
            entry = history.get(prompt_id)
            if entry:
                outputs = self._parse_outputs(entry)
                if outputs:
                    print(f"[POLL] Done! {len(outputs)} outputs", flush=True)
                    return outputs
                else:
                    print(f"[POLL] Entry exists but no outputs parsed", flush=True)
            else:
                print(f"[POLL] No entry for {prompt_id} yet", flush=True)
            if _time.time() > deadline:
                raise TimeoutError(f"Generation timed out after {timeout}s")
            await asyncio.sleep(poll_interval)

    def _parse_outputs(self, history_entry: dict) -> list[dict]:
        """Parse output image info from a history entry."""
        outputs_list = []
        for node_id, node_output in history_entry.get("outputs", {}).items():
            images = node_output.get("images", [])
            if isinstance(images, list):
                for img in images:
                    if isinstance(img, dict):
                        outputs_list.append({
                            "filename": img.get("filename", ""),
                            "subfolder": img.get("subfolder", ""),
                            "type": img.get("type", "output"),
                        })
        return outputs_list

    async def extract_outputs(self, prompt_id: str) -> list[dict]:
        """Get output image info from history after execution completes."""
        history = await self.get_history(prompt_id)
        entry = history.get(prompt_id)
        if not entry:
            raise RuntimeError(f"No history entry for prompt_id {prompt_id}")

        outputs_list = []
        for node_id, node_output in entry.get("outputs", {}).items():
            for item in node_output:
                if item.get("type") == "output":
                    for img in item.get("images", []):
                        outputs_list.append({
                            "filename": img.get("filename", ""),
                            "subfolder": img.get("subfolder", ""),
                            "type": img.get("type", "output"),
                        })
        return outputs_list
