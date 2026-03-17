from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Protocol

import pandas as pd
from pydantic import BaseModel

from ..types import TargetFormat


class TaskPlugin(Protocol):
    name: str
    description: str
    result_model: type[BaseModel]

    def build_prompt_engineering_prompt(
        self,
        prompt_template: str,
        target_format: TargetFormat,
        hint: str,
        custom_prompt: str | None,
    ) -> str: ...

    def build_structured_json_prompt(
        self,
        prompt_template: str,
        custom_prompt: str | None,
    ) -> str: ...

    def target_df_from_json(self, target_json: str) -> pd.DataFrame: ...

    def normalize_df(self, df: pd.DataFrame) -> pd.DataFrame: ...

    def result_to_df(self, payload: Any) -> pd.DataFrame: ...


@dataclass(frozen=True)
class BaseTask:
    name: str
    description: str
    result_model: type[BaseModel]

    def build_prompt_engineering_prompt(
        self,
        prompt_template: str,
        target_format: TargetFormat,
        hint: str,
        custom_prompt: str | None,
    ) -> str:
        if custom_prompt:
            return custom_prompt
        return prompt_template.format(target_format=target_format.value, hint=hint)

    def build_structured_json_prompt(
        self,
        prompt_template: str,
        custom_prompt: str | None,
    ) -> str:
        if custom_prompt:
            return custom_prompt
        return prompt_template

    def target_df_from_json(self, target_json: str) -> pd.DataFrame:
        return pd.DataFrame(json.loads(target_json))

    def normalize_df(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.reset_index(drop=True)

    def result_to_df(self, payload: Any) -> pd.DataFrame:
        if isinstance(payload, str):
            model = self.result_model.model_validate_json(payload)
        elif isinstance(payload, list):
            model = self.result_model.model_validate(payload)
        else:
            model = (
                payload
                if isinstance(payload, self.result_model)
                else self.result_model.model_validate(payload)
            )

        root = getattr(model, "root", None)
        if root is None:
            return pd.DataFrame([model.model_dump()])
        return pd.DataFrame([item.model_dump() for item in root])
