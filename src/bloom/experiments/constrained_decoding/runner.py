from __future__ import annotations

from time import perf_counter

import pandas as pd

from ...clients import openrouter_client_for_config
from ...task_core.base import TaskPlugin
from ...types import ExperimentConfig, ExperimentKind, Record, TargetFormat
from ..common import ExperimentOutcome, assert_task_frames_equal, build_record


def run_constrained_decoding_experiment(
    config: ExperimentConfig,
    task: TaskPlugin,
    extraction_prompt: str,
    target_df: pd.DataFrame,
) -> list[Record]:
    if config.kind != ExperimentKind.API:
        raise ValueError("Invalid experiment kind for constrained-decoding runner")

    client = openrouter_client_for_config(config)

    outcome = ExperimentOutcome()

    prompt_text = config.custom_prompt or extraction_prompt

    try:
        start = perf_counter()
        response = client.responses.parse(
            model=config.model,
            input=[
                {"role": "system", "content": "Extract structured country records."},
                {"role": "user", "content": prompt_text},
            ],
            text_format=task.result_model,
        )
        outcome.response_time = perf_counter() - start

        usage = getattr(response, "usage", None)
        if usage and hasattr(usage, "total_tokens"):
            outcome.total_tokens = int(usage.total_tokens or 0)

        payload = response.output_parsed
        response_df = task.result_to_df(payload)

        assert_task_frames_equal(task, response_df, target_df)
    except AssertionError:
        outcome.correct = False
    except Exception as e:
        outcome.success = False
        outcome.correct = False
        outcome.error_type = e.__class__.__name__
        outcome.error_msg = str(e) if str(e) else None

    return [build_record(config, TargetFormat.JSON.value, outcome)]
