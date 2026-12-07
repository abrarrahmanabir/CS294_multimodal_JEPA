"""Leakage-safe deterministic split creation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .containers import MultimodalData, SplitIndices


def _split_units(unit_ids: np.ndarray, strata: np.ndarray, config: dict, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    train_fraction = config["train_fraction"]
    val_fraction = config["validation_fraction"]
    test_fraction = config["test_fraction"]
    if unit_ids.size < 3:
        raise ValueError("At least three independent cells/groups are required for train/validation/test splits.")
    _, counts = np.unique(strata, return_counts=True)
    first_stratify = strata if counts.size > 0 and counts.min() >= 2 else None
    try:
        train, remainder = train_test_split(
            unit_ids, train_size=train_fraction, random_state=seed, shuffle=True, stratify=first_stratify
        )
    except ValueError:
        train, remainder = train_test_split(
            unit_ids, train_size=train_fraction, random_state=seed, shuffle=True, stratify=None
        )
    strata_lookup = dict(zip(unit_ids.tolist(), strata.tolist()))
    remainder_strata = np.asarray([strata_lookup[x] for x in remainder])
    _, remainder_counts = np.unique(remainder_strata, return_counts=True)
    second_stratify = remainder_strata if remainder_counts.size > 0 and remainder_counts.min() >= 2 else None
    try:
        validation, test = train_test_split(
            remainder,
            test_size=test_fraction / (val_fraction + test_fraction),
            random_state=seed,
            shuffle=True,
            stratify=second_stratify,
        )
    except ValueError:
        validation, test = train_test_split(
            remainder,
            test_size=test_fraction / (val_fraction + test_fraction),
            random_state=seed,
            shuffle=True,
            stratify=None,
        )
    return train, validation, test


def create_splits(data: MultimodalData, config: dict, seed: int) -> SplitIndices:
    obs = data.obs.copy()
    split_cfg = config["split"]
    stratify_keys = split_cfg["stratify_keys"]
    missing_keys = [key for key in stratify_keys if key not in obs.columns]
    if missing_keys:
        raise KeyError(f"Split stratification columns not found: {missing_keys}")

    # availability = np.select(
    #     [data.rna_observed & data.atac_observed, data.rna_observed, data.atac_observed],
    #     ["paired", "rna_only", "atac_only"],
    # )

    availability = np.select(
        [data.rna_observed & data.atac_observed, data.rna_observed, data.atac_observed],
        ["paired", "rna_only", "atac_only"],
        default="unobserved",
    )

    if stratify_keys:
        metadata_strata = obs[stratify_keys].astype(object).fillna("__missing__").astype(str).agg("|".join, axis=1).to_numpy()
        row_strata = np.char.add(np.char.add(availability.astype(str), "|"), metadata_strata.astype(str))
    else:
        row_strata = availability.astype(str)

    group_key = split_cfg["group_key"]
    if group_key is None:
        units = np.arange(data.n_cells, dtype=np.int64)
        train, validation, test = _split_units(units, row_strata, split_cfg, seed)
        result = SplitIndices(np.sort(train), np.sort(validation), np.sort(test))
        result.validate_complete(data.n_cells)
        return result

    if group_key not in obs.columns:
        raise KeyError(f"Split group column not found: {group_key}")
    groups = obs[group_key].astype(str).to_numpy()
    unique_groups = pd.unique(groups)
    group_strata = []
    for group in unique_groups:
        selected = groups == group
        if stratify_keys:
            values = np.unique(row_strata[selected])
            if values.size != 1:
                raise ValueError(
                    f"Group {group!r} has multiple stratification labels. Use group-level metadata or remove stratify_keys."
                )
            group_strata.append(values[0])
        else:
            group_strata.append(
                f"rows={selected.sum()}|rna={data.rna_observed[selected].sum()}|atac={data.atac_observed[selected].sum()}"
            )
    train_groups, val_groups, test_groups = _split_units(
        np.asarray(unique_groups), np.asarray(group_strata), split_cfg, seed
    )
    result = SplitIndices(
        np.flatnonzero(np.isin(groups, train_groups)),
        np.flatnonzero(np.isin(groups, val_groups)),
        np.flatnonzero(np.isin(groups, test_groups)),
    )
    result.validate_complete(data.n_cells)
    return result

