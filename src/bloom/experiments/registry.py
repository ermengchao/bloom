from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ..task_core.base import TaskPlugin
from ..types import ExperimentConfig, ExperimentKind, ExperimentRunner, TaskBundle

PromptBuilder = Callable[[TaskPlugin, TaskBundle, ExperimentConfig], str]


@dataclass(frozen=True)
class ExperimentDefinition:
    runner: ExperimentRunner
    build_prompt: PromptBuilder


def _build_prompt_engineering_prompt(
    task: TaskPlugin,
    bundle: TaskBundle,
    config: ExperimentConfig,
) -> str:
    return bundle.prompt_template


def _build_structured_json_prompt(
    task: TaskPlugin,
    bundle: TaskBundle,
    config: ExperimentConfig,
) -> str:
    return task.build_structured_json_prompt(
        bundle.prompt_template,
        config.custom_prompt,
    )


def get_experiment_definition(kind: ExperimentKind) -> ExperimentDefinition:
    if kind == ExperimentKind.PROMPT:
        from .prompt_engineering import run_prompt_engineering_experiment

        return ExperimentDefinition(
            runner=run_prompt_engineering_experiment,
            build_prompt=_build_prompt_engineering_prompt,
        )

    if kind == ExperimentKind.POSTPROCESS:
        from .post_validation import run_post_validation_experiment

        return ExperimentDefinition(
            runner=run_post_validation_experiment,
            build_prompt=_build_structured_json_prompt,
        )

    if kind == ExperimentKind.API:
        from .constrained_decoding import run_constrained_decoding_experiment

        return ExperimentDefinition(
            runner=run_constrained_decoding_experiment,
            build_prompt=_build_structured_json_prompt,
        )

    raise ValueError(f"Unsupported experiment kind: {kind}")
