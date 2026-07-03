"""High-level ComfyUI image generation controller for Oreo.

Bridges the async ComfyUI world (aiohttp, asyncio) to the synchronous
SSE streaming world using background threads and queue.Queue.
"""
from __future__ import annotations

import asyncio
import queue
import random
import threading
import time as _time
import uuid
from pathlib import Path

from src.oreo.comfy.comfy_client import ComfyClient
from src.oreo.comfy.config import AppConfig
from src.oreo.comfy.image_store import ImageStore
from src.oreo.comfy.workflow_manager import WorkflowManager


class ComfyController:
    """Orchestrate ComfyUI image generation from Oreo's chat system."""

    def __init__(
        self,
        config: AppConfig,
        client: ComfyClient,
        workflow_manager: WorkflowManager,
        image_store: ImageStore,
    ):
        self.config = config
        self.client = client
        self.workflow_manager = workflow_manager
        self.image_store = image_store

    def generate_image(
        self,
        prompt: str,
        progress_queue: queue.Queue,
        negative_prompt: str = "",
        workflow_name: str | None = None,
        steps: int | None = None,
        cfg: float | None = None,
        seed: int = -1,
        input_image: str | None = None,
    ) -> dict:
        """Synchronous entry point. Runs async generation in its own event loop.

        input_image: local file path to use as input for img2img workflows.
        Returns: {"image_url": ..., "filename": ..., "generation_id": ...}
        """
        return asyncio.run(self._generate(
            prompt, progress_queue, negative_prompt,
            workflow_name, steps, cfg, seed, input_image,
        ))

    async def _generate(
        self,
        prompt: str,
        progress_queue: queue.Queue,
        negative_prompt: str = "",
        workflow_name: str | None = None,
        steps: int | None = None,
        cfg: float | None = None,
        seed: int = -1,
        input_image: str | None = None,
    ) -> dict:
        defaults = self.config.defaults
        wf_name = workflow_name or defaults.workflow
        steps = steps if steps is not None else defaults.steps
        cfg = cfg if cfg is not None else defaults.cfg
        seed = seed if seed != -1 else random.randint(1, 2**31 - 1)

        generation_id = uuid.uuid4().hex[:12]

        progress_queue.put({
            "type": "generating",
            "generation_id": generation_id,
            "prompt": prompt,
        })

        try:
            wf = self.workflow_manager.load_workflow(wf_name)

            # Upload input image for img2img workflows
            if input_image:
                img_filename = await self.client.upload_image(input_image)
                wf = self.workflow_manager.inject_input_image(
                    wf, img_filename, workflow_name=wf_name,
                )

            wf = self.workflow_manager.inject_prompt(
                wf, positive=prompt,
                negative=negative_prompt or None,
                workflow_name=wf_name,
            )
            wf = self.workflow_manager.override_parameters(
                wf,
                {"seed": seed, "steps": steps, "cfg": cfg},
                workflow_name=wf_name,
            )

            prompt_id = await self.client.queue_prompt(wf)

            deadline = _time.time() + self.config.comfyui.timeout
            while True:
                history = await self.client.get_history(prompt_id)
                entry = history.get(prompt_id)
                if entry:
                    outputs = self.client._parse_outputs(entry)
                    if outputs:
                        break
                if _time.time() > deadline:
                    raise TimeoutError("Generation timed out")
                await asyncio.sleep(self.config.comfyui.poll_interval)
                progress_queue.put({
                    "type": "progress",
                    "generation_id": generation_id,
                    "node": "generating",
                    "value": 50,
                    "max": 100,
                })

            out = outputs[0]
            image_bytes = await self.client.get_image(
                out["filename"], out["subfolder"], out["type"]
            )
            local_filename = f"gen_{generation_id}.png"
            self.image_store.get_image_path(local_filename).write_bytes(image_bytes)

            result = {
                "image_url": f"/api/comfy/images/{local_filename}",
                "filename": local_filename,
                "generation_id": generation_id,
                "prompt": prompt,
            }

            progress_queue.put({
                "type": "completed",
                "generation_id": generation_id,
                "image_url": result["image_url"],
                "filename": local_filename,
            })

            return result

        except Exception as e:
            error_msg = str(e)
            progress_queue.put({
                "type": "error",
                "generation_id": generation_id,
                "error": error_msg,
            })
            raise

    def generate_in_thread(
        self,
        prompt: str,
        progress_queue: queue.Queue,
        **kwargs,
    ) -> threading.Thread:
        """Run generation in a daemon thread. Posts results to progress_queue."""

        def _run():
            try:
                self.generate_image(prompt, progress_queue, **kwargs)
            except Exception:
                pass  # Error already posted in _generate

        t = threading.Thread(target=_run, daemon=True)
        t.start()
        return t
