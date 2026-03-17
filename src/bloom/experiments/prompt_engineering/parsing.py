from __future__ import annotations

import json
import re
from io import StringIO
from typing import Callable

import pandas as pd
import tomlkit
import yaml

from ...types import TargetFormat


def extract_code_block(text: str) -> str:
    match = re.search(r"```[^\n]*\n?", text)
    if not match:
        return text.strip()

    start = match.end()
    end = text.find("```", start)
    if end == -1:
        return text[start:].strip()
    return text[start:end].strip()


def parser_for_format(target_format: TargetFormat) -> Callable[[str], pd.DataFrame]:
    if target_format == TargetFormat.TSV:
        return lambda text: pd.read_csv(StringIO(text), sep="\t")
    if target_format == TargetFormat.CSV:
        return lambda text: pd.read_csv(StringIO(text))
    if target_format == TargetFormat.COLUMNAR_JSON:
        return lambda text: pd.DataFrame(json.loads(text))
    if target_format == TargetFormat.YAML:
        return lambda text: pd.DataFrame(yaml.safe_load(text))
    if target_format == TargetFormat.TOML:
        return lambda text: pd.DataFrame(tomlkit.loads(text)["countries"])
    return lambda text: pd.DataFrame(json.loads(text))


def format_hint(target_format: TargetFormat) -> str:
    if target_format == TargetFormat.CSV:
        return "Wrap any values with commas in quotes."
    if target_format == TargetFormat.COLUMNAR_JSON:
        return "Return a top-level object with fields as keys and values as lists."
    if target_format == TargetFormat.YAML:
        return "Return a top-level list."
    if target_format == TargetFormat.TOML:
        return "Return an array of tables with the name 'countries'."
    return ""
