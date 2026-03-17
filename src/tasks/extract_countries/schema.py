from __future__ import annotations

from pydantic import BaseModel, RootModel


class CountryRecord(BaseModel):
    name: str
    leaderName: str
    leaderDOB: str
    leaderSO: str
    population: int
    area: int


class CountryDataset(RootModel[list[CountryRecord]]):
    pass


class CountryEnvelope(BaseModel):
    countries: list[CountryRecord]
