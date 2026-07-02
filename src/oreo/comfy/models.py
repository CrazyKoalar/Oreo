from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class GenerateRequest(BaseModel):
    workflow: str = "default"
    positive_prompt: str
    negative_prompt: str = ""
    seed: int = -1
    steps: int = 20
    cfg: float = 7.0


class GenerateResponse(BaseModel):
    generation_id: str
    status: str


class GenerationStatus(BaseModel):
    generation_id: str
    prompt_id: Optional[str] = None
    status: str
    progress: Optional[int] = None
    max_progress: Optional[int] = None
    current_node: Optional[str] = None
    image_url: Optional[str] = None
    error_message: Optional[str] = None
    comfyui_outputs: list[dict] = []
    comfyui_cleaned: bool = False
    created_at: str
    completed_at: Optional[str] = None
    request: GenerateRequest


class WorkflowParameter(BaseModel):
    name: str
    label: str
    default: Optional[str] = None


class WorkflowInfo(BaseModel):
    name: str
    has_positive: bool = False
    has_negative: bool = False
    parameters: list[str] = []


class HealthResponse(BaseModel):
    status: str
    comfyui_connected: bool
    comfyui_url: str


class ErrorResponse(BaseModel):
    detail: str
