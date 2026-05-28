from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import plotly.express as px
from plotly.graph_objects import Figure
from plotly.subplots import make_subplots


LEGACY_EXPERIMENT_NAMES = {
    "prompt_constraint": "prompt_engineering",
    "postprocess_pydantic_ai": "post_validation",
    "api_constraint": "constrained_decoding",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate Plotly report for results")
    parser.add_argument(
        "--results-dir",
        default="results",
        help="directory containing experiment CSV files",
    )
    parser.add_argument(
        "--output",
        default="results/plotly_report.html",
        help="output HTML file path",
    )
    return parser


def load_results(results_dir: Path) -> pd.DataFrame:
    csv_paths = sorted(results_dir.rglob("*.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"No CSV files found under {results_dir}")

    frames: list[pd.DataFrame] = []
    for csv_path in csv_paths:
        df = pd.read_csv(csv_path)
        if df.empty:
            continue

        if "experiment" not in df.columns:
            df["experiment"] = csv_path.parent.name
        if "task_id" not in df.columns:
            df["task_id"] = "unknown"
        if "prompt_type" in df.columns:
            df = df.drop(columns=["prompt_type"])

        df["source_file"] = csv_path.name
        df["experiment"] = df["experiment"].replace(LEGACY_EXPERIMENT_NAMES)
        df["success"] = df["success"].astype(str).str.lower().eq("true")
        df["correct"] = df["correct"].astype(str).str.lower().eq("true")
        frames.append(df)

    if not frames:
        raise ValueError(f"No non-empty CSV files found under {results_dir}")

    return pd.concat(frames, ignore_index=True)


def summarize_results(df: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    summary = (
        df.groupby(group_columns, dropna=False)
        .agg(
            runs=("target_format", "count"),
            success_rate=("success", "mean"),
            correct_rate=("correct", "mean"),
            avg_response_time=("response_time", "mean"),
            avg_total_tokens=("total_tokens", "mean"),
        )
        .reset_index()
    )

    summary["success_rate"] = summary["success_rate"] * 100
    summary["correct_rate"] = summary["correct_rate"] * 100
    return summary.sort_values(group_columns).reset_index(drop=True)


def make_metric_figure(
    summary: pd.DataFrame,
    metric: str,
    x_column: str,
    color_column: str,
    title: str,
    yaxis_title: str,
    legend_title: str,
    show_legend: bool = True,
) -> Figure:
    fig = px.bar(
        summary,
        x=x_column,
        y=metric,
        color=color_column,
        barmode="group",
        hover_data={
            "runs": True,
            "success_rate": ":.2f",
            "correct_rate": ":.2f",
            "avg_response_time": ":.2f",
            "avg_total_tokens": ":.2f",
            x_column: True,
            color_column: True,
            metric: ":.2f",
        },
        title=title,
    )
    fig.update_traces(texttemplate="%{y:.2f}", textposition="outside")
    fig.update_layout(
        xaxis_title=x_column.replace("_", " ").title(),
        yaxis_title=yaxis_title,
        legend_title_text=legend_title,
        showlegend=show_legend,
    )
    return fig


def build_dashboard(summary: pd.DataFrame) -> Figure:
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Success Rate (%)",
            "Correct Rate (%)",
            "Avg Response Time (s)",
            "Avg Total Tokens",
        ),
        specs=[[{"type": "xy"}, {"type": "xy"}], [{"type": "xy"}, {"type": "xy"}]],
    )

    figures = [
        make_metric_figure(
            summary,
            "success_rate",
            "experiment",
            "model",
            "Success Rate",
            "Percent",
            "Model",
        ),
        make_metric_figure(
            summary,
            "correct_rate",
            "experiment",
            "model",
            "Correct Rate",
            "Percent",
            "Model",
        ),
        make_metric_figure(
            summary,
            "avg_response_time",
            "experiment",
            "model",
            "Average Response Time",
            "Seconds",
            "Model",
        ),
        make_metric_figure(
            summary,
            "avg_total_tokens",
            "experiment",
            "model",
            "Average Total Tokens",
            "Tokens",
            "Model",
        ),
    ]

    for index, metric_fig in enumerate(figures, start=1):
        row = 1 if index <= 2 else 2
        col = 1 if index in {1, 3} else 2
        for trace in metric_fig.data:
            fig.add_trace(trace, row=row, col=col)

    fig.update_layout(
        title="Bloom Experiment Results",
        template="plotly_white",
        height=900,
        width=1400,
        barmode="group",
    )
    return fig


def build_run_dashboard(summary: pd.DataFrame, title: str) -> Figure:
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Success Rate (%)",
            "Correct Rate (%)",
            "Avg Response Time (s)",
            "Avg Total Tokens",
        ),
        specs=[[{"type": "xy"}, {"type": "xy"}], [{"type": "xy"}, {"type": "xy"}]],
    )

    figures = [
        make_metric_figure(
            summary,
            "success_rate",
            "target_format",
            "target_format",
            "Success Rate by Format",
            "Percent",
            "Target Format",
            show_legend=False,
        ),
        make_metric_figure(
            summary,
            "correct_rate",
            "target_format",
            "target_format",
            "Correct Rate by Format",
            "Percent",
            "Target Format",
            show_legend=False,
        ),
        make_metric_figure(
            summary,
            "avg_response_time",
            "target_format",
            "target_format",
            "Average Response Time by Format",
            "Seconds",
            "Target Format",
            show_legend=False,
        ),
        make_metric_figure(
            summary,
            "avg_total_tokens",
            "target_format",
            "target_format",
            "Average Total Tokens by Format",
            "Tokens",
            "Target Format",
            show_legend=False,
        ),
    ]

    for index, metric_fig in enumerate(figures, start=1):
        row = 1 if index <= 2 else 2
        col = 1 if index in {1, 3} else 2
        for trace in metric_fig.data:
            fig.add_trace(trace, row=row, col=col)

    fig.update_layout(
        title=title,
        template="plotly_white",
        height=900,
        width=1400,
        barmode="group",
    )
    return fig


def write_dashboard(fig: Figure, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.lower()
    if suffix == ".html":
        fig.write_html(output_path, include_plotlyjs="cdn")
    else:
        fig.write_image(output_path)
    return output_path


def run_plot(results_dir: Path, output_path: Path) -> Path:
    df = load_results(results_dir)
    summary = summarize_results(df, ["experiment", "model"])
    fig = build_dashboard(summary)
    return write_dashboard(fig, output_path)


def run_plot_for_file(results_file: Path, output_path: Path) -> Path:
    df = pd.read_csv(results_file)
    if df.empty:
        raise ValueError(f"No rows found in {results_file}")

    if "experiment" not in df.columns:
        df["experiment"] = results_file.parent.name
    if "task_id" not in df.columns:
        df["task_id"] = "unknown"
    if "prompt_type" in df.columns:
        df = df.drop(columns=["prompt_type"])

    df["experiment"] = df["experiment"].replace(LEGACY_EXPERIMENT_NAMES)
    df["success"] = df["success"].astype(str).str.lower().eq("true")
    df["correct"] = df["correct"].astype(str).str.lower().eq("true")

    summary = summarize_results(df, ["target_format"])
    task_id = str(df["task_id"].iloc[0])
    experiment = str(df["experiment"].iloc[0])
    model = str(df["model"].iloc[0])
    fig = build_run_dashboard(summary, f"{task_id} - {experiment} - {model}")
    return write_dashboard(fig, output_path)


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    output_path = run_plot(Path(args.results_dir), Path(args.output))
    print(f"Wrote Plotly report to {output_path}")


if __name__ == "__main__":
    main()
