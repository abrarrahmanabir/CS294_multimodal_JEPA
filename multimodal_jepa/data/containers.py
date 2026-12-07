"""Validated, dataset-agnostic containers used by the package."""

from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse


def as_csr_float32(matrix: Any) -> sparse.csr_matrix:
    """Return a canonical float32 CSR matrix without mutating the source."""

    if sparse.issparse(matrix):
        result = matrix.tocsr().astype(np.float32, copy=False)
    else:
        result = sparse.csr_matrix(np.asarray(matrix, dtype=np.float32))
    result.sum_duplicates()
    result.sort_indices()
    return result


def _as_names(values: Any, expected: int, prefix: str) -> np.ndarray:
    if values is None:
        result = np.asarray([f"{prefix}_{i}" for i in range(expected)], dtype=str)
    else:
        result = np.asarray(values, dtype=str)
    if result.shape != (expected,):
        raise ValueError(f"Expected {expected} {prefix} names, found shape {result.shape}.")
    if len(set(result.tolist())) != expected:
        raise ValueError(f"{prefix} names must be unique.")
    return result


@dataclass
class MultimodalData:
    """Raw aligned RNA/ATAC matrices and cell metadata.

    Missing modalities are represented by zero rows plus explicit boolean masks. The masks,
    rather than matrix sums, are authoritative after construction.
    """

    rna: sparse.csr_matrix
    atac: sparse.csr_matrix
    rna_observed: np.ndarray
    atac_observed: np.ndarray
    obs: pd.DataFrame
    rna_feature_names: np.ndarray | None = None
    atac_feature_names: np.ndarray | None = None
    cell_ids: np.ndarray | None = None
    _signature_cache: dict[str, Any] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.rna = as_csr_float32(self.rna)
        self.atac = as_csr_float32(self.atac)
        if self.rna.shape[0] != self.atac.shape[0]:
            raise ValueError("RNA and ATAC matrices must have the same number of aligned rows.")
        n_cells = self.rna.shape[0]
        self.rna_observed = np.asarray(self.rna_observed, dtype=bool)
        self.atac_observed = np.asarray(self.atac_observed, dtype=bool)
        if self.rna_observed.shape != (n_cells,) or self.atac_observed.shape != (n_cells,):
            raise ValueError("Availability masks must contain one boolean per cell.")
        if np.any(~(self.rna_observed | self.atac_observed)):
            raise ValueError("Every cell must have at least one observed modality.")
        if len(self.obs) != n_cells:
            raise ValueError("obs must have one row per aligned cell.")
        self.obs = self.obs.copy()
        self.rna_feature_names = _as_names(self.rna_feature_names, self.rna.shape[1], "rna_feature")
        self.atac_feature_names = _as_names(self.atac_feature_names, self.atac.shape[1], "atac_feature")
        self.cell_ids = _as_names(self.cell_ids, n_cells, "cell")
        if np.any(self.rna.data < 0) or np.any(self.atac.data < 0):
            raise ValueError("RNA and ATAC inputs must be nonnegative.")

    @classmethod
    def from_matrices(
        cls,
        rna: Any,
        atac: Any,
        *,
        rna_observed: Any | None = None,
        atac_observed: Any | None = None,
        obs: pd.DataFrame | None = None,
        rna_feature_names: Any | None = None,
        atac_feature_names: Any | None = None,
        cell_ids: Any | None = None,
    ) -> "MultimodalData":
        """Construct programmatically without AnnData or MuData."""

        rna_csr = as_csr_float32(rna)
        atac_csr = as_csr_float32(atac)
        n_cells = rna_csr.shape[0]
        if rna_observed is None:
            rna_observed = np.asarray(rna_csr.getnnz(axis=1)).ravel() > 0
        if atac_observed is None:
            atac_observed = np.asarray(atac_csr.getnnz(axis=1)).ravel() > 0
        if obs is None:
            obs = pd.DataFrame(index=np.arange(n_cells))
        return cls(
            rna=rna_csr,
            atac=atac_csr,
            rna_observed=rna_observed,
            atac_observed=atac_observed,
            obs=obs,
            rna_feature_names=rna_feature_names,
            atac_feature_names=atac_feature_names,
            cell_ids=cell_ids,
        )

    @property
    def n_cells(self) -> int:
        return self.rna.shape[0]

    @property
    def n_batches(self) -> int:
        return int(self.obs["_mmj_batch_code"].nunique()) if "_mmj_batch_code" in self.obs else 1

    def signature(self) -> dict[str, Any]:
        """Stable content signature used to reject incompatible checkpoints."""

        if self._signature_cache is not None:
            return copy.deepcopy(self._signature_cache)

        digest = hashlib.sha256()
        for values in (self.cell_ids, self.rna_feature_names, self.atac_feature_names):
            for value in values:
                digest.update(str(value).encode("utf-8"))
                digest.update(b"\0")
        digest.update(self.rna_observed.tobytes())
        digest.update(self.atac_observed.tobytes())
        digest.update(pd.util.hash_pandas_object(self.obs.astype(str), index=True).to_numpy(dtype=np.uint64).tobytes())
        for matrix in (self.rna, self.atac):
            digest.update(memoryview(np.asarray(matrix.shape, dtype=np.int64)).cast("B"))
            digest.update(memoryview(np.ascontiguousarray(matrix.indptr, dtype=np.int64)).cast("B"))
            digest.update(memoryview(np.ascontiguousarray(matrix.indices, dtype=np.int64)).cast("B"))
            digest.update(memoryview(np.ascontiguousarray(matrix.data, dtype=np.float32)).cast("B"))
        self._signature_cache = {
            "n_cells": self.n_cells,
            "n_rna_features": self.rna.shape[1],
            "n_atac_features": self.atac.shape[1],
            "n_batches": self.n_batches,
            "structure_sha256": digest.hexdigest(),
        }
        return copy.deepcopy(self._signature_cache)


@dataclass(frozen=True)
class SplitIndices:
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "train", np.asarray(self.train, dtype=np.int64))
        object.__setattr__(self, "validation", np.asarray(self.validation, dtype=np.int64))
        object.__setattr__(self, "test", np.asarray(self.test, dtype=np.int64))
        sets = [set(self.train.tolist()), set(self.validation.tolist()), set(self.test.tolist())]
        if not sets[0].isdisjoint(sets[1]) or not sets[0].isdisjoint(sets[2]) or not sets[1].isdisjoint(sets[2]):
            raise ValueError("Train, validation, and test indices overlap.")

    def validate_complete(self, n_cells: int) -> None:
        combined = set(self.train.tolist()) | set(self.validation.tolist()) | set(self.test.tolist())
        if combined != set(range(n_cells)):
            raise ValueError("Split indices do not cover every cell exactly once.")

    def as_dict(self) -> dict[str, np.ndarray]:
        return {"train": self.train, "validation": self.validation, "test": self.test}


@dataclass
class PreparedData:
    """Raw reconstruction targets, transformed encoder inputs, metadata, and splits."""

    raw: MultimodalData
    rna_input: sparse.csr_matrix
    atac_input: sparse.csr_matrix
    splits: SplitIndices
    batch_codes: np.ndarray
    batch_categories: list[str]
    preprocessing_summary: dict[str, Any]

    def __post_init__(self) -> None:
        self.rna_input = as_csr_float32(self.rna_input)
        self.atac_input = as_csr_float32(self.atac_input)
        if self.rna_input.shape != self.raw.rna.shape or self.atac_input.shape != self.raw.atac.shape:
            raise ValueError("Encoder inputs must match raw target matrix shapes.")
        self.batch_codes = np.asarray(self.batch_codes, dtype=np.int64)
        if self.batch_codes.shape != (self.raw.n_cells,):
            raise ValueError("batch_codes must contain one value per cell.")
        self.splits.validate_complete(self.raw.n_cells)

