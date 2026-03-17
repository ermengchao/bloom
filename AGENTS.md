# AGENTS.md
Guidance for agentic coding tools operating in this repository.

## Project Overview
- Language: Python
- Python version: `>=3.14` (from `pyproject.toml`)
- Dependency manager: `uv` (`uv.lock` present)
- Main entrypoints: `bloom` / `python -m bloom.cli`
- Task assets: `src/tasks/<task_id>/prompt.txt`, `src/tasks/<task_id>/target.json`, `src/tasks/<task_id>/task.toml`, `src/tasks/<task_id>/schema.py`, `src/tasks/<task_id>/task.py`
- Outputs: CSV records, Plotly HTML reports, and Plotly image exports
- Repo uses a `src/` layout with task plugins under `src/tasks/`

## Environment Setup
Use repo root as working directory.
```bash
uv sync
```
Fallback if `uv` is unavailable:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Build and Run Commands
There is no compile/build pipeline; script execution is the effective build step.
Run benchmark:
```bash
uv run bloom run <task_id> --mode prompt_engineering --model <model> --endpoint <endpoint>
```
Example:
```bash
uv run bloom run extract_countries --mode prompt_engineering --model gpt-4.1-mini --endpoint https://openrouter.ai/api/v1
```
Example with local endpoint:
```bash
uv run bloom run extract_countries --mode prompt_engineering --model qwen3:14b --endpoint http://127.0.0.1:11434/v1
```
Generate run result plus visualization:
```bash
uv run bloom run extract_countries --mode prompt_engineering --model gpt-4.1-mini --endpoint https://openrouter.ai/api/v1 --visualization
```
List available tasks:
```bash
uv run bloom tasks list
```
Run plotting:
```bash
uv run bloom plot
```
Run OpenAI schema sample:
```bash
uv run python openai@schema_constraint.py
```
Run Ollama schema sample:
```bash
uv run python ollama@schema_constraint.py
```

## Lint / Format / Type Check
No lint/format/type tools are configured at repo level yet.
If adding them, use `uv run` and store config in `pyproject.toml`.
Recommended command shapes (after setup):
```bash
uv run ruff check .
uv run ruff format .
uv run mypy .
```
Do not claim these pass unless tools/config are explicitly added.

## Test Commands
No first-party tests currently exist.
When adding tests, use `pytest` and a `tests/` directory.
Run all tests:
```bash
uv run pytest
```
Run one file:
```bash
uv run pytest tests/test_<module>.py
```
Run one test function (preferred for fast iteration):
```bash
uv run pytest tests/test_<module>.py::test_<name>
```
Run by keyword:
```bash
uv run pytest -k "normalize_df"
```
Stop on first failure:
```bash
uv run pytest -x
```

## Code Style Guidelines
Match existing style in `bloom.py` and `draw_plot.py`.

### Imports
- Keep `from __future__ import annotations` first when used.
- Group imports: stdlib, third-party, local.
- Prefer explicit imports; avoid wildcard imports.
- Keep import order deterministic within each group.

### Formatting
- Follow PEP 8 and 4-space indentation.
- Prefer readable multi-line code over dense one-liners.
- Use double quotes consistently (current repo style).
- Keep functions focused and single-purpose.
- Add comments only for non-obvious logic.

### Types
- Add type hints for public functions and complex helpers.
- Prefer built-in generics (`list[str]`, `dict[str, Any]`).
- Use `TypedDict` for fixed-shape records.
- Use `Enum` for constrained value sets.
- Keep return types explicit.

### Naming
- `snake_case`: functions, variables, helpers.
- `PascalCase`: classes, enums, exceptions.
- Favor descriptive names (`target_format`, `response_time`).
- Use short loop vars only in very local scopes.

### Error Handling
- Use domain-specific exceptions for evaluation flows.
- Catch narrowly; avoid broad `except Exception` unless required.
- Preserve cause chaining (`raise ... from e`) when wrapping errors.
- Keep structured error fields (type/message) for recorded outputs.
- Fail fast on missing input files/arguments.

### Data and Parsing
- Use `pathlib.Path` instead of string path concatenation.
- Read/write text with explicit UTF-8 encoding.
- Keep parsers format-specific and isolated.
- Normalize DataFrames before equality checks when format noise exists.
- Prefer deterministic post-processing before assertions.

### Script Patterns
- Prefer `main()` plus `if __name__ == "__main__": main()` for new scripts.
- Validate CLI args early and print concise usage text.
- Keep side effects (API calls/writes) easy to locate.
- Avoid new import-time side effects in modules.

## LLM/API Conventions
- Endpoint selection is runtime-driven via `--endpoint`; if omitted, CLI prompts for it interactively.
- OpenRouter credentials come from `OPENROUTER_API_KEY`.
- Custom endpoints do not receive OpenRouter attribution headers.
- `--visualization` on `bloom run` generates a Plotly image next to the output CSV; default format is `png`, with optional `png`/`svg`/`jpg` selection.
- Prompt text is formatted via `str.format(target_format=..., hint=...)`.
- Model output may contain fenced code blocks; extract payload before parse.
- Benchmark records are persisted to CSV for plotting/analysis.

## Files and Artifacts to Treat Carefully
- `.venv/` is local environment state; do not edit/commit generated internals.
- `uv.lock` should change only with intentional dependency updates.
- `results/*.csv`, `results/*.html`, root CSV files, and Plotly image exports are generated artifacts.

## Cursor and Copilot Rules
Checked repository-specific rule files:
- `.cursor/rules/`: not found
- `.cursorrules`: not found
- `.github/copilot-instructions.md`: not found
No Cursor/Copilot instruction overlays are currently present.

## Agent Checklist
- Read `pyproject.toml` and target scripts before editing.
- Keep edits minimal and aligned with requested behavior.
- If adding dependencies, update `pyproject.toml` and `uv.lock`.
- If adding tests, include a single-test command in verification notes.
- Report commands actually run and blockers (e.g., missing API key).
