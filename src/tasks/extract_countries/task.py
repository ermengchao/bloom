from __future__ import annotations

import re
from typing import Any

import pandas as pd

from bloom.normalization import normalize_df
from bloom.task_core.base import BaseTask

from .schema import CountryDataset, CountryEnvelope


class ExtractCountriesTask(BaseTask):
    def build_structured_json_prompt(
        self,
        prompt_template: str,
        custom_prompt: str | None,
    ) -> str:
        if custom_prompt:
            return custom_prompt

        source_text = _source_text_from_prompt_template(prompt_template)
        return _build_json_extraction_prompt(source_text)

    def normalize_df(self, df: pd.DataFrame) -> pd.DataFrame:
        return normalize_df(df)

    def result_to_df(self, payload: Any) -> pd.DataFrame:
        if isinstance(payload, CountryEnvelope):
            return pd.DataFrame([item.model_dump() for item in payload.countries])
        if isinstance(payload, CountryDataset):
            return pd.DataFrame([item.model_dump() for item in payload.root])
        if isinstance(payload, dict) and "countries" in payload:
            return pd.DataFrame(payload["countries"])
        return super().result_to_df(payload)


def _source_text_from_prompt_template(prompt_template: str) -> str:
    match = re.search(r"<source_text>(.*?)</source_text>", prompt_template, re.DOTALL)
    if not match:
        return prompt_template.strip()
    return match.group(1).strip()


def _build_json_extraction_prompt(source_text: str) -> str:
    return (
        "Extract countries from the source text and return a JSON object with key 'countries'. "
        "The value of 'countries' must be an array with fields: "
        "name, leaderName, leaderDOB, leaderSO, population, area. "
        "Use 'Unknown' when a field is missing. "
        "For leaderDOB format dates as 'Month dd, yyyy'.\n\n"
        f"<source_text>\n{source_text}\n</source_text>"
    )


def build_task() -> ExtractCountriesTask:
    return ExtractCountriesTask(
        name="Extract Countries",
        description="Extract country leader, population, and area records from text",
        result_model=CountryEnvelope,
    )
