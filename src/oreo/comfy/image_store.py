import os
import uuid
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Optional

from src.oreo.comfy.models import GenerateRequest


class GenerationRecord:
    """Metadata for a single generation."""

    def __init__(
        self,
        generation_id: str,
        workflow_name: str,
        request: GenerateRequest,
    ):
        self.generation_id = generation_id
        self.prompt_id: Optional[str] = None
        self.workflow_name = workflow_name
        self.status = "queued"
        self.request = request
        self.image_filename: Optional[str] = None
        self.comfyui_outputs: list[dict] = []
        self.comfyui_cleaned: bool = False
        self.error_message: Optional[str] = None
        self.current_node: Optional[str] = None
        self.progress: int = 0
        self.max_progress: int = 0
        self.created_at = datetime.now().isoformat()
        self.completed_at: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "generation_id": self.generation_id,
            "prompt_id": self.prompt_id,
            "status": self.status,
            "progress": self.progress if self.status == "executing" else None,
            "max_progress": self.max_progress if self.status == "executing" else None,
            "current_node": self.current_node,
            "image_url": f"/api/images/{self.image_filename}" if self.image_filename else None,
            "comfyui_outputs": self.comfyui_outputs,
            "comfyui_cleaned": self.comfyui_cleaned,
            "error_message": self.error_message,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
            "request": self.request.model_dump(),
        }


class ImageStore:
    """Manages image file storage and generation history."""

    def __init__(self, output_dir: str, max_history: int = 50):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_history = max_history
        self._records: deque[GenerationRecord] = deque(maxlen=max_history)
        self._by_id: dict[str, GenerationRecord] = {}

    def create_record(self, request: GenerateRequest, workflow_name: str) -> str:
        """Create a new generation record. Returns generation_id."""
        gen_id = uuid.uuid4().hex[:12]
        record = GenerationRecord(gen_id, workflow_name, request)
        self._records.appendleft(record)
        self._by_id[gen_id] = record
        return gen_id

    def update_progress(
        self,
        generation_id: str,
        prompt_id: str,
        status: str,
        current_node: Optional[str] = None,
        progress: int = 0,
        max_progress: int = 0,
    ) -> None:
        record = self._by_id.get(generation_id)
        if record:
            record.prompt_id = prompt_id
            record.status = status
            if current_node:
                record.current_node = current_node
            record.progress = progress
            record.max_progress = max_progress

    def update_completed(
        self, generation_id: str, image_filename: str,
        comfyui_outputs: list[dict] | None = None,
    ) -> None:
        record = self._by_id.get(generation_id)
        if record:
            record.status = "completed"
            record.image_filename = image_filename
            record.comfyui_outputs = comfyui_outputs or []
            record.completed_at = datetime.now().isoformat()

    def update_error(self, generation_id: str, error: str) -> None:
        record = self._by_id.get(generation_id)
        if record:
            record.status = "error"
            record.error_message = error
            record.completed_at = datetime.now().isoformat()

    def get_record(self, generation_id: str) -> Optional[GenerationRecord]:
        return self._by_id.get(generation_id)

    def get_history(self, limit: int = 20) -> list[dict]:
        records = list(self._records)[:limit]
        return [r.to_dict() for r in records]

    def delete_record(self, generation_id: str) -> bool:
        record = self._by_id.pop(generation_id, None)
        if record is None:
            return False
        # Remove from deque
        self._records = deque(
            [r for r in self._records if r.generation_id != generation_id],
            maxlen=self.max_history,
        )
        # Delete image file
        if record.image_filename:
            img_path = self.output_dir / record.image_filename
            if img_path.exists():
                img_path.unlink()
        return True

    def get_image_path(self, filename: str) -> Path:
        return self.output_dir / filename
