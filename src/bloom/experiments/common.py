from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from pandas.testing import assert_frame_equal

from ..task_core.base import TaskPlugin
from ..types import ExperimentConfig, Record


@dataclass
class ExperimentOutcome:
    success: bool = True
    correct: bool = True
    response_time: float = 0.0
    total_tokens: int = 0
    error_type: str | None = None
    error_msg: str | None = None


def assert_task_frames_equal(
    task: TaskPlugin,
    response_df: pd.DataFrame,
    target_df: pd.DataFrame,
) -> None:
    assert_frame_equal(
        task.normalize_df(response_df),
        task.normalize_df(target_df),
        check_dtype=False,
        check_like=True,
    )


def build_record(
    config: ExperimentConfig,
    target_format: str,
    outcome: ExperimentOutcome,
) -> Record:
    return Record(
        task_id=config.task_id,
        experiment=config.kind.value,
        model=config.model,
        target_format=target_format,
        success=outcome.success,
        correct=outcome.correct,
        response_time=outcome.response_time,
        total_tokens=outcome.total_tokens,
        error_type=outcome.error_type,
        error_msg=outcome.error_msg,
    )
