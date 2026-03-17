from __future__ import annotations

import importlib
import re
import tomllib
from pathlib import Path
from types import ModuleType

from ..types import TaskBundle, TaskManifest
from .base import TaskPlugin

TASK_ID_PATTERN = re.compile(r"^[a-z]+(?:_[a-z0-9]+)+$")


def package_root() -> Path:
    return Path(__file__).resolve().parent.parent


def tasks_root() -> Path:
    return package_root().parent / "tasks"


def task_id_is_valid(task_id: str) -> bool:
    return bool(TASK_ID_PATTERN.fullmatch(task_id))


def discover_task_ids(tasks_dir: Path | None = None) -> list[str]:
    root = tasks_dir or tasks_root()
    if not root.exists():
        return []

    task_ids: list[str] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or not task_id_is_valid(entry.name):
            continue
        if (entry / "task.toml").exists() and (entry / "task.py").exists():
            task_ids.append(entry.name)
    return task_ids


def load_task_manifest(task_id: str, tasks_dir: Path | None = None) -> TaskManifest:
    root = tasks_dir or tasks_root()
    if not task_id_is_valid(task_id):
        raise ValueError(f"Invalid task_id '{task_id}'")

    task_dir = root / task_id
    manifest_path = task_dir / "task.toml"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing task manifest: {manifest_path}")

    data = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    if "task_id" in data:
        raise ValueError(
            f"Do not set task_id in {manifest_path}; use the directory name '{task_id}'"
        )

    name = str(data.get("name", task_id))
    description = str(data.get("description", ""))
    prompt_path = task_dir / "prompt.txt"
    target_path = task_dir / "target.json"
    if not prompt_path.exists():
        raise FileNotFoundError(f"Missing task prompt: {prompt_path}")
    if not target_path.exists():
        raise FileNotFoundError(f"Missing task target: {target_path}")

    return TaskManifest(
        task_id=task_id,
        name=name,
        description=description,
        task_dir=task_dir,
        prompt_path=prompt_path,
        target_path=target_path,
    )


def discover_task_manifests(tasks_dir: Path | None = None) -> list[TaskManifest]:
    root = tasks_dir or tasks_root()
    return [load_task_manifest(task_id, root) for task_id in discover_task_ids(root)]


def load_task_bundle(task_id: str, tasks_dir: Path | None = None) -> TaskBundle:
    manifest = load_task_manifest(task_id, tasks_dir)
    prompt_path: Path = manifest.prompt_path
    target_path: Path = manifest.target_path
    return TaskBundle(
        task_id=task_id,
        prompt_template=prompt_path.read_text(encoding="utf-8"),
        target_json=target_path.read_text(encoding="utf-8"),
    )


def _load_task_module(task_id: str) -> ModuleType:
    return importlib.import_module(f"tasks.{task_id}.task")


def _validate_task_plugin(task_id: str, plugin: object) -> TaskPlugin:
    required = [
        "name",
        "description",
        "result_model",
        "build_prompt_engineering_prompt",
        "build_structured_json_prompt",
        "target_df_from_json",
        "normalize_df",
        "result_to_df",
    ]
    missing = [attr for attr in required if not hasattr(plugin, attr)]
    if missing:
        joined = ", ".join(missing)
        raise TypeError(f"Task '{task_id}' is missing required attributes: {joined}")
    return plugin  # type: ignore[return-value]


def get_task(task_id: str) -> TaskPlugin:
    load_task_manifest(task_id)
    module = _load_task_module(task_id)

    if hasattr(module, "build_task"):
        plugin = module.build_task()
    elif hasattr(module, "TASK"):
        plugin = module.TASK
    else:
        raise AttributeError(
            f"Task module 'tasks.{task_id}.task' must export build_task() or TASK"
        )

    return _validate_task_plugin(task_id, plugin)


def get_task_registry() -> dict[str, TaskPlugin]:
    return {task_id: get_task(task_id) for task_id in discover_task_ids()}
