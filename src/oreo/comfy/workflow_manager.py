import copy
import json
import random
from pathlib import Path
from typing import Optional

from .config import AppConfig, WorkflowConfig


class WorkflowManager:
    """Load ComfyUI workflow JSON templates and inject parameters."""

    def __init__(self, config: AppConfig):
        self.config = config
        self._cache: dict[str, dict] = {}

    def load_workflow(self, name: str) -> dict:
        """Load a workflow JSON from disk. Returns a deep copy."""
        if name in self._cache:
            return copy.deepcopy(self._cache[name])

        wf_config = self.config.get_workflow_config(name)
        wf_path = Path(wf_config.path)
        if not wf_path.exists():
            raise FileNotFoundError(f"Workflow file not found: {wf_path}")

        with open(wf_path, "r", encoding="utf-8") as f:
            workflow = json.load(f)

        self._cache[name] = workflow
        return copy.deepcopy(workflow)

    def list_workflows(self) -> list[dict]:
        """Return metadata for all configured workflows."""
        result = []
        for name, wf_config in self.config.workflows.items():
            wf_path = Path(wf_config.path)
            if not wf_path.exists():
                continue
            try:
                workflow = self.load_workflow(name)
            except Exception:
                continue

            info = {
                "name": name,
                "has_positive": False,
                "has_negative": False,
                "parameters": [],
            }

            # Detect prompt nodes
            prompt_nodes = self._detect_prompt_nodes(workflow)
            info["has_positive"] = len(prompt_nodes) >= 1
            info["has_negative"] = len(prompt_nodes) >= 2

            # Detect sampler parameters
            params = self._detect_sampler_params(workflow)
            info["parameters"] = params

            result.append(info)
        return result

    def inject_prompt(
        self,
        workflow: dict,
        positive: str,
        negative: Optional[str] = None,
        workflow_name: str = "default",
    ) -> dict:
        """Inject positive and negative prompts into a workflow copy."""
        wf = copy.deepcopy(workflow)
        wf_config = self.config.get_workflow_config(workflow_name)

        prompt_nodes = self._detect_prompt_nodes(wf)

        if wf_config.prompt_nodes:
            # Explicit mapping
            pos_cfg = wf_config.prompt_nodes.get("positive")
            neg_cfg = wf_config.prompt_nodes.get("negative")
            if pos_cfg:
                self._set_node_field(wf, pos_cfg["node_id"], pos_cfg["field"], positive)
            if neg_cfg and negative is not None:
                self._set_node_field(wf, neg_cfg["node_id"], neg_cfg["field"], negative)
        else:
            # Auto-detect
            if len(prompt_nodes) == 0:
                raise ValueError(
                    "No CLIPTextEncode nodes found in workflow. "
                    "Add prompt_nodes mapping in config.yaml."
                )
            # First = positive
            pn = prompt_nodes[0]
            self._set_node_field(wf, pn["node_id"], pn.get("field", "text"), positive)
            # Second = negative
            if len(prompt_nodes) >= 2 and negative is not None:
                pn = prompt_nodes[1]
                self._set_node_field(wf, pn["node_id"], pn.get("field", "text"), negative)

        return wf

    def override_parameters(
        self,
        workflow: dict,
        params: dict,
        workflow_name: str = "default",
    ) -> dict:
        """Override KSampler parameters in a workflow copy.

        Supported keys: seed, steps, cfg, sampler_name, scheduler, denoise.
        """
        wf = copy.deepcopy(workflow)
        wf_config = self.config.get_workflow_config(workflow_name)

        if not params:
            return wf

        field_map = {
            "seed": "seed",
            "steps": "steps",
            "cfg": "cfg",
            "sampler": "sampler_name",
            "sampler_name": "sampler_name",
            "scheduler": "scheduler",
            "denoise": "denoise",
        }

        if wf_config.param_nodes:
            for param_key, node_cfg in wf_config.param_nodes.items():
                if param_key in params:
                    self._set_node_field(
                        wf, node_cfg["node_id"], node_cfg["field"], params[param_key]
                    )
        else:
            sampler_nodes = self._detect_sampler_nodes(wf)
            if sampler_nodes:
                sn = sampler_nodes[0]
                for user_key, value in params.items():
                    field = field_map.get(user_key, user_key)
                    self._set_node_field(wf, sn["node_id"], field, value)

        return wf

    def inject_input_image(
        self,
        workflow: dict,
        image_filename: str,
        workflow_name: str = "default",
    ) -> dict:
        """Set the filename for the first LoadImage node (img2img workflows)."""
        wf = copy.deepcopy(workflow)
        load_nodes = self._detect_load_image_nodes(wf)
        if not load_nodes:
            raise ValueError(
                "No LoadImage node found in workflow. "
                "img2img workflows require a LoadImage node."
            )
        ln = load_nodes[0]
        self._set_node_field(wf, ln["node_id"], "image", image_filename)
        return wf

    # ── Auto-detection helpers ──────────────────────────────────────

    def _detect_load_image_nodes(self, workflow: dict) -> list[dict]:
        """Find LoadImage nodes. Returns list of {node_id, title}."""
        nodes = []
        for key, node in self._iter_nodes(workflow):
            class_type = node.get("class_type", "")
            if class_type == "LoadImage":
                nodes.append({
                    "node_id": key,
                    "title": node.get("_meta", {}).get("title", class_type),
                })
        nodes.sort(key=lambda n: int(n["node_id"]) if n["node_id"].isdigit() else n["node_id"])
        return nodes

    # Node class types that encode text prompts and their prompt input field name
    _PROMPT_ENCODE_TYPES: dict[str, str] = {
        "CLIPTextEncode": "text",
        "TextEncodeQwenImageEditPlus": "prompt",
    }

    def _detect_prompt_nodes(self, workflow: dict) -> list[dict]:
        """Find text-encode nodes (CLIPTextEncode, QwenImageEdit, etc.).
        Returns list of {node_id, title, field} sorted by node_id."""
        nodes = []
        for key, node in self._iter_nodes(workflow):
            class_type = node.get("class_type", "")
            field = self._PROMPT_ENCODE_TYPES.get(class_type)
            if field:
                nodes.append({
                    "node_id": key,
                    "title": node.get("_meta", {}).get("title", class_type),
                    "field": field,
                })
        nodes.sort(key=lambda n: int(n["node_id"]) if n["node_id"].isdigit() else n["node_id"])
        return nodes

    def _detect_sampler_nodes(self, workflow: dict) -> list[dict]:
        """Find KSampler nodes. Returns list of {node_id, title}."""
        nodes = []
        for key, node in self._iter_nodes(workflow):
            class_type = node.get("class_type", "")
            if "KSampler" in class_type or "Sampler" in class_type:
                nodes.append({
                    "node_id": key,
                    "title": node.get("_meta", {}).get("title", class_type),
                })
        nodes.sort(key=lambda n: int(n["node_id"]) if n["node_id"].isdigit() else n["node_id"])
        return nodes

    def _detect_sampler_params(self, workflow: dict) -> list[str]:
        """Return list of overridable parameter names found in the first KSampler node."""
        sampler_nodes = self._detect_sampler_nodes(workflow)
        if not sampler_nodes:
            return []

        nodes = self._get_nodes_dict(workflow)
        sn = nodes[sampler_nodes[0]["node_id"]]
        inputs = sn.get("inputs", {})

        param_names = []
        recognized = {"seed", "steps", "cfg", "sampler_name", "scheduler", "denoise"}
        for key in inputs:
            if key in recognized:
                param_names.append(key)
        return param_names

    # ── Internal helpers ────────────────────────────────────────────

    def _get_nodes_dict(self, workflow: dict) -> dict:
        """Get the nodes dict from a workflow, handling different API formats."""
        # ComfyUI API format: workflow is the prompt, with nodes at top level
        if "nodes" in workflow:
            return workflow["nodes"] if isinstance(workflow["nodes"], dict) else {}
        # Alternative: nodes are direct children (old format)
        return workflow

    def _iter_nodes(self, workflow: dict):
        """Iterate over (node_id, node_data) pairs."""
        nodes = self._get_nodes_dict(workflow)
        for key, value in nodes.items():
            if isinstance(value, dict) and "class_type" in value:
                yield key, value

    def _set_node_field(
        self, workflow: dict, node_id: str, field: str, value
    ) -> None:
        """Set a field on a node's inputs, creating the inputs dict if needed."""
        nodes = self._get_nodes_dict(workflow)
        if node_id not in nodes:
            raise ValueError(
                f"Node '{node_id}' not found in workflow. "
                f"Available nodes: {list(nodes.keys())}"
            )
        node = nodes[node_id]
        if "inputs" not in node:
            node["inputs"] = {}
        node["inputs"][field] = value
