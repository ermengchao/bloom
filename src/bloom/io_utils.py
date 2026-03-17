from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

from .task_core.loader import (
    discover_task_manifests,
    load_task_bundle,
    load_task_manifest,
)
from .types import Record


def package_root() -> Path:
    return Path(__file__).resolve().parent


def save_records(records: list[Record], output_dir: Path | None = None) -> Path:
    root = output_dir or Path.cwd() / "results"
    root.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    constraint_type = records[0].experiment if records else "experiment"
    grouped_dir = root / constraint_type
    grouped_dir.mkdir(parents=True, exist_ok=True)
    file_path = grouped_dir / f"{constraint_type}_{ts}.csv"

    fields = [
        "task_id",
        "experiment",
        "model",
        "target_format",
        "success",
        "correct",
        "response_time",
        "total_tokens",
        "error_type",
        "error_msg",
    ]

    with file_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow(record.to_dict())

    return file_path
