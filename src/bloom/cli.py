from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from .experiments.registry import get_experiment_definition
from .io_utils import (
    discover_task_manifests,
    load_task_bundle,
    load_task_manifest,
    save_records,
)
from .task_core import discover_task_ids, get_task
from .types import ExperimentConfig, ExperimentKind, TargetFormat, TaskManifest


def _pick_option(title: str, options: Sequence[str], default_index: int = 1) -> int:
    print(f"\n{title}")
    for i, option in enumerate(options, start=1):
        print(f"  {i}. {option}")

    raw = input(f"Select [default {default_index}]: ").strip()
    if not raw:
        return default_index

    try:
        selected = int(raw)
    except ValueError:
        return default_index
    if selected < 1 or selected > len(options):
        return default_index
    return selected


def _task_manifest_interactive() -> TaskManifest:
    manifests = discover_task_manifests()
    if not manifests:
        raise FileNotFoundError("No task manifests found under src/tasks/")

    options = [f"{m.name} ({m.task_id})" for m in manifests]
    choice = _pick_option("Choose task:", options)
    return manifests[choice - 1]


def _model_interactive(default_model: str = "gpt-4.1-mini") -> str:
    raw = input(f"Model name [default {default_model}]: ").strip()
    return raw or default_model


def _custom_prompt_interactive() -> str | None:
    raw = input("Custom prompt override (optional, press Enter to skip): ").strip()
    return raw or None


def _endpoint_interactive() -> str | None:
    raw = input(
        "Endpoint base URL (required, e.g. https://openrouter.ai/api/v1): "
    ).strip()
    return raw or None


def _target_formats_interactive() -> list[TargetFormat]:
    options = list(TargetFormat)
    labels = [fmt.value for fmt in options]

    print("\nChoose formats for prompt-constrained experiment:")
    for i, label in enumerate(labels, start=1):
        print(f"  {i}. {label}")
    print("  a. all")

    raw = input("Select comma-separated indexes [default a]: ").strip().lower()
    if not raw or raw == "a":
        return options

    selected: list[TargetFormat] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        if token.isdigit():
            idx = int(token)
            if 1 <= idx <= len(options):
                selected.append(options[idx - 1])

    return selected or options


def build_config_interactive() -> ExperimentConfig:
    option = _pick_option(
        "Choose experiment mode:",
        [
            "Prompt engineering (CSV/TSV/JSON/YAML/TOML)",
            "Post validation (pydantic_ai -> JSON)",
            "Constrained decoding (provider structured JSON)",
        ],
    )
    kind = [ExperimentKind.PROMPT, ExperimentKind.POSTPROCESS, ExperimentKind.API][
        option - 1
    ]
    task_manifest = _task_manifest_interactive()
    model = _model_interactive()
    endpoint = _endpoint_interactive()
    if not endpoint:
        raise ValueError("Endpoint is required")
    custom_prompt = _custom_prompt_interactive()
    selected_formats = (
        _target_formats_interactive() if kind == ExperimentKind.PROMPT else None
    )

    return ExperimentConfig(
        task_id=task_manifest.task_id,
        kind=kind,
        model=model,
        endpoint=endpoint,
        custom_prompt=custom_prompt,
        selected_formats=selected_formats,
    )


def run_experiment(config: ExperimentConfig):
    task = get_task(config.task_id)
    bundle = load_task_bundle(config.task_id)
    target_df = task.target_df_from_json(bundle.target_json)
    definition = get_experiment_definition(config.kind)
    prompt_text = definition.build_prompt(task, bundle, config)
    return definition.runner(config, task, prompt_text, target_df)


def _list_tasks() -> None:
    task_ids = discover_task_ids()
    if not task_ids:
        print("No tasks found")
        return

    for task_id in task_ids:
        manifest = load_task_manifest(task_id)
        task = get_task(task_id)
        suffix = f": {manifest.description}" if manifest.description else ""
        print(f"- {task_id} ({task.name}){suffix}")


def _parse_selected_formats(raw_formats: str | None) -> list[TargetFormat] | None:
    if not raw_formats:
        return None

    raw = [x.strip() for x in raw_formats.split(",") if x.strip()]
    mapping = {fmt.value.upper(): fmt for fmt in TargetFormat}
    return [mapping[name.upper()] for name in raw if name.upper() in mapping]


def _build_run_config(args: argparse.Namespace) -> ExperimentConfig:
    if not args.task_id or not args.mode or not args.model:
        return build_config_interactive()

    endpoint = args.endpoint or _endpoint_interactive()
    if not endpoint:
        raise ValueError("Endpoint is required")

    manifest = load_task_manifest(args.task_id)
    return ExperimentConfig(
        task_id=manifest.task_id,
        kind=ExperimentKind(args.mode),
        model=args.model,
        endpoint=endpoint,
        custom_prompt=args.prompt,
        selected_formats=_parse_selected_formats(args.formats),
    )


def _visualization_suffix(value: str | None) -> str | None:
    if value is None:
        return None
    return f".{value.lower()}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Bloom experiment launcher")
    subparsers = parser.add_subparsers(dest="command")

    run_parser = subparsers.add_parser("run", help="run an experiment")
    run_parser.add_argument(
        "task_id", nargs="?", help="task id, e.g. extract_countries"
    )
    run_parser.add_argument(
        "--interactive", action="store_true", help="force interactive mode"
    )
    run_parser.add_argument(
        "--mode",
        choices=[e.value for e in ExperimentKind],
        help="non-interactive mode",
    )
    run_parser.add_argument("--model", help="model name")
    run_parser.add_argument(
        "--endpoint",
        help="OpenAI-compatible base URL; prompts if omitted",
    )
    run_parser.add_argument("--prompt", help="custom prompt override")
    run_parser.add_argument(
        "--formats",
        help="comma-separated target formats for prompt mode, e.g. CSV,TSV,JSON",
    )
    run_parser.add_argument(
        "--visualization",
        nargs="?",
        const="png",
        choices=["png", "svg", "jpg"],
        help="generate a Plotly image next to the results CSV; defaults to png",
    )

    plot_parser = subparsers.add_parser("plot", help="generate Plotly report")
    plot_parser.add_argument(
        "--results-dir",
        default="results",
        help="directory containing experiment CSV files",
    )
    plot_parser.add_argument(
        "--output",
        default="results/plotly_report.html",
        help="output HTML file path",
    )

    tasks_parser = subparsers.add_parser("tasks", help="task management commands")
    tasks_parser.add_argument("task_command", choices=["list"], help="task action")
    args = parser.parse_args()

    if args.command == "plot":
        from .plotting import run_plot

        output_path = run_plot(Path(args.results_dir), Path(args.output))
        print(f"Wrote Plotly report to {output_path}")
        return

    if args.command == "tasks":
        if args.task_command == "list":
            _list_tasks()
            return

    if args.command not in {None, "run"}:
        parser.error(f"Unknown command: {args.command}")

    if args.command is None:
        config = build_config_interactive()
    elif args.interactive:
        config = build_config_interactive()
    else:
        config = _build_run_config(args)

    records = run_experiment(config)
    output_file = save_records(records)
    visualization_file = None

    visualization_suffix = _visualization_suffix(getattr(args, "visualization", None))
    if visualization_suffix is not None:
        from .plotting import run_plot_for_file

        visualization_file = run_plot_for_file(
            output_file,
            output_file.with_suffix(visualization_suffix),
        )

    print("\nExperiment completed")
    print(f"- task: {config.task_id}")
    print(f"- mode: {config.kind.value}")
    print(f"- model: {config.model}")
    if config.endpoint:
        print(f"- endpoint: {config.endpoint}")
    print(f"- output: {output_file}")
    if visualization_file is not None:
        print(f"- visualization: {visualization_file}")
    print(f"- success: {sum(1 for r in records if r.success)}/{len(records)}")
    print(f"- correct: {sum(1 for r in records if r.correct)}/{len(records)}")


if __name__ == "__main__":
    main()
