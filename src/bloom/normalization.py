from __future__ import annotations

import re

import pandas as pd


def normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    df2 = df.copy()

    if "leaderDOB" in df2.columns:
        s = df2["leaderDOB"].astype(str).str.strip()
        mask = s.ne("Unknown") & s.ne("nan") & s.ne("None")

        normalized = s.copy()
        pattern = re.compile(r"^([A-Za-z]+)\s+(\d{1,2}),\s*(\d{4})$", re.ASCII)
        for idx, value in s.loc[mask].items():
            match = pattern.match(value)
            if match:
                month, day, year = match.groups()
                normalized.loc[idx] = f"{month} {int(day):02d}, {year}"

        parsed = pd.to_datetime(normalized.where(mask), errors="coerce", format=None)
        df2.loc[mask, "leaderDOB"] = parsed.dt.strftime("%B %d, %Y")

        bad = mask & parsed.isna()
        df2.loc[bad, "leaderDOB"] = s.loc[bad]
        df2.loc[~mask, "leaderDOB"] = "Unknown"

    for col in ["name", "leaderName", "leaderSO"]:
        if col in df2.columns:
            df2[col] = df2[col].astype(str).str.strip()

    df2 = df2.reindex(sorted(df2.columns), axis=1)
    df2 = df2.reset_index(drop=True)
    return df2
