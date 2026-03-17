from __future__ import annotations

from time import perf_counter

import pandas as pd

from ...clients import pydantic_ai_model_for_config
from ...errors import ParseError
from ...task_core.base import TaskPlugin
from ...types import ExperimentConfig, ExperimentKind, Record, TargetFormat
from ..common import ExperimentOutcome, assert_task_frames_equal, build_record


def _extract_result_payload(result):
    if hasattr(result, "output"):
        payload = result.output
    elif hasattr(result, "data"):
        payload = result.data
    else:
        raise ParseError("Unsupported pydantic_ai result object")

    return payload


def run_post_validation_experiment(
    config: ExperimentConfig,
    task: TaskPlugin,
    extraction_prompt: str,
    target_df: pd.DataFrame,
) -> list[Record]:
    from pydantic_ai import Agent

    if config.kind != ExperimentKind.POSTPROCESS:
        raise ValueError("Invalid experiment kind for post-validation runner")

    agent = Agent(
        pydantic_ai_model_for_config(config),
        output_type=task.result_model,
        system_prompt="Return only structured data that matches the schema.",
    )

    outcome = ExperimentOutcome()

    prompt_text = config.custom_prompt or extraction_prompt

    try:
        start = perf_counter()
        result = agent.run_sync(prompt_text)
        outcome.response_time = perf_counter() - start

        if hasattr(result, "usage"):
            usage_obj = result.usage()
            if hasattr(usage_obj, "total_tokens"):
                outcome.total_tokens = int(usage_obj.total_tokens or 0)

        payload = _extract_result_payload(result)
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
