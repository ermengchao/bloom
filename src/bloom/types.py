from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable


class ExperimentKind(str, Enum):
    PROMPT = "prompt_engineering"
    POSTPROCESS = "post_validation"
    API = "constrained_decoding"


class TargetFormat(str, Enum):
    TSV = "TSV"
    CSV = "CSV"
    JSON = "JSON"
    COLUMNAR_JSON = "columnar JSON"
    YAML = "YAML"
    TOML = "TOML"


@dataclass
class TaskBundle:
    task_id: str
    prompt_template: str
    target_json: str


@dataclass
class TaskManifest:
    task_id: str
    name: str
    description: str
    task_dir: Path
    prompt_path: Path
    target_path: Path


@dataclass
class ExperimentConfig:
    task_id: str
    kind: ExperimentKind
    model: str
    endpoint: str | None = None
    custom_prompt: str | None = None
    selected_formats: list[TargetFormat] | None = None


@dataclass
class Record:
    task_id: str
    experiment: str
    model: str
    target_format: str
    success: bool
    correct: bool
    response_time: float
    total_tokens: int
    error_type: str | None = None
    error_msg: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "task_id": self.task_id,
            "experiment": self.experiment,
            "model": self.model,
            "target_format": self.target_format,
            "success": self.success,
            "correct": self.correct,
            "response_time": self.response_time,
            "total_tokens": self.total_tokens,
        }
        if self.error_type:
            payload["error_type"] = self.error_type
        if self.error_msg:
            payload["error_msg"] = self.error_msg
        return payload


ExperimentRunner = Callable[..., list[Record]]
