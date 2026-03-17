from __future__ import annotations

import pandas as pd
from time import perf_counter

from ...clients import openrouter_client_for_config
from ...errors import EvalError, NoResponseError, ParseError
from ...task_core.base import TaskPlugin
from ...types import ExperimentConfig, ExperimentKind, Record, TargetFormat
from ..common import ExperimentOutcome, assert_task_frames_equal, build_record
from .parsing import extract_code_block, format_hint, parser_for_format


def run_prompt_engineering_experiment(
    config: ExperimentConfig,
    task: TaskPlugin,
    prompt_template: str,
    target_df: pd.DataFrame,
) -> list[Record]:
    if config.kind != ExperimentKind.PROMPT:
        raise ValueError("Invalid experiment kind for prompt-engineering runner")

    client = openrouter_client_for_config(config)
    selected = config.selected_formats or list(TargetFormat)
    records: list[Record] = []

    for target_format in selected:
        outcome = ExperimentOutcome()

        prompt_text = task.build_prompt_engineering_prompt(
            prompt_template=prompt_template,
            target_format=target_format,
            hint=format_hint(target_format),
            custom_prompt=config.custom_prompt,
        )

        try:
            start = perf_counter()
            response_raw = client.chat.completions.create(
                model=config.model,
                messages=[{"role": "user", "content": prompt_text}],
            )
            outcome.response_time = perf_counter() - start

            response = (
                response_raw.choices[0].message.content
                if response_raw.choices
                else None
            )
            usage = getattr(response_raw, "usage", None)
            outcome.total_tokens = usage.total_tokens if usage else 0

            if not response:
                raise NoResponseError()

            object_text = extract_code_block(response)
            parser = parser_for_format(target_format)

            try:
                response_df = parser(object_text)
            except Exception as e:
                raise ParseError() from e

            try:
                assert_task_frames_equal(task, response_df, target_df)
            except AssertionError:
                outcome.correct = False

        except EvalError as e:
            outcome.success = False
            outcome.correct = False
            outcome.error_type = e.__class__.__name__
            outcome.error_msg = str(e) if str(e) else None

        records.append(build_record(config, target_format.value, outcome))

    return records
