"""Bitext customer-support dataset loader.

Downloads the dataset from HuggingFace on first access and caches it as a
pandas DataFrame in process memory. HuggingFace also caches the raw files
on disk (under ~/.cache/huggingface), so subsequent runs are fast.
"""

from __future__ import annotations

from functools import lru_cache
from typing import List

import pandas as pd
from datasets import load_dataset

DATASET_ID = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"


@lru_cache(maxsize=1)
def get_dataframe() -> pd.DataFrame:
    """Return the Bitext dataset as a pandas DataFrame.

    Columns: flags, instruction, category, intent, response.
    """
    ds = load_dataset(DATASET_ID, split="train")
    df = ds.to_pandas()
    # Normalise category/intent to uppercase / lowercase respectively so that
    # users can type "REFUND" or "refund" interchangeably in queries.
    df["category"] = df["category"].astype(str).str.strip().str.upper()
    df["intent"] = df["intent"].astype(str).str.strip().str.lower()
    return df


def unique_categories() -> List[str]:
    """Return sorted list of unique categories in the dataset."""
    return sorted(get_dataframe()["category"].unique().tolist())


def unique_intents(category: str | None = None) -> List[str]:
    """Return sorted list of unique intents, optionally filtered to one category."""
    df = get_dataframe()
    if category:
        df = df[df["category"] == category.strip().upper()]
    return sorted(df["intent"].unique().tolist())
