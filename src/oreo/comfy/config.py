from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


@dataclass
class ComfyUIConfig:
    base_url: str = "http://127.0.0.1:8188"
    timeout: int = 120
    poll_interval: float = 0.5
    output_dir: str = ""


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8000


@dataclass
class DefaultsConfig:
    workflow: str = "default"
    steps: int = 20
    cfg: float = 7.0
    seed: int = -1


@dataclass
class WorkflowConfig:
    path: str
    prompt_nodes: Optional[dict] = None
    param_nodes: Optional[dict] = None


@dataclass
class OutputConfig:
    dir: str = "outputs"
    max_history: int = 50


@dataclass
class AppConfig:
    comfyui: ComfyUIConfig
    server: ServerConfig
    defaults: DefaultsConfig
    workflows: dict[str, WorkflowConfig]
    output: OutputConfig

    @classmethod
    def from_yaml(cls, path: str = "config.yaml") -> "AppConfig":
        from pathlib import Path as _Path
        config_path = _Path(path)
        if not config_path.is_absolute():
            config_path = _Path(__file__).resolve().parents[3] / path
        with open(str(config_path), "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        comfyui = ComfyUIConfig(**raw.get("comfyui", {}))
        server = ServerConfig(**raw.get("server", {}))
        defaults = DefaultsConfig(**raw.get("defaults", {}))
        output = OutputConfig(**raw.get("output", {}))

        workflows = {}
        for name, wf_data in raw.get("workflows", {}).items():
            workflows[name] = WorkflowConfig(
                path=wf_data["path"],
                prompt_nodes=wf_data.get("prompt_nodes"),
                param_nodes=wf_data.get("param_nodes"),
            )

        return cls(
            comfyui=comfyui,
            server=server,
            defaults=defaults,
            workflows=workflows,
            output=output,
        )

    def get_workflow_path(self, name: str) -> Path:
        wf = self.workflows.get(name)
        if wf is None:
            raise ValueError(f"Workflow '{name}' not found in config")
        return Path(wf.path)

    def get_workflow_config(self, name: str) -> WorkflowConfig:
        wf = self.workflows.get(name)
        if wf is None:
            raise ValueError(f"Workflow '{name}' not found in config")
        return wf
