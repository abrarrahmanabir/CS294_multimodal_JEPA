"""Sparse feature filtering and encoder-input transformations."""

from __future__ import annotations

import numpy as np
from scipy import sparse

from .containers import MultimodalData, as_csr_float32


def select_features(
    matrix: sparse.csr_matrix,
    observed: np.ndarray,
    *,
    min_cells: int,
    min_fraction: float,
    max_features: int | None,
) -> np.ndarray:
    """Select features by detection among cells where the modality is observed."""

    observed_count = int(np.sum(observed))
    if observed_count == 0:
        raise ValueError("Cannot filter a modality with no observed cells.")
    threshold = max(int(min_cells), int(np.ceil(min_fraction * observed_count)))
    detected = np.asarray(matrix[observed].getnnz(axis=0)).ravel()
    keep = np.flatnonzero(detected >= threshold)
    if max_features is not None and keep.size > max_features:
        order = np.lexsort((keep, -detected[keep]))
        keep = np.sort(keep[order[: int(max_features)]])
    if keep.size == 0:
        raise ValueError("Feature filtering removed all features from a modality.")
    return keep.astype(np.int64)


def transform_rna(matrix: sparse.csr_matrix, method: str, target_sum: float) -> sparse.csr_matrix:
    result = as_csr_float32(matrix).copy()
    if method == "none":
        return result
    if method == "log1p":
        result.data = np.log1p(result.data)
        return result
    if method == "log1p_library_size":
        totals = np.asarray(result.sum(axis=1)).ravel()
        scale = np.divide(float(target_sum), totals, out=np.zeros_like(totals, dtype=np.float32), where=totals > 0)
        result = sparse.diags(scale).dot(result).tocsr()
        result.data = np.log1p(result.data)
        return result
    raise ValueError(f"Unknown RNA transformation: {method}")


def transform_atac(
    matrix: sparse.csr_matrix, method: str, tfidf_scale: float, observed: np.ndarray
) -> sparse.csr_matrix:
    result = as_csr_float32(matrix).copy()
    if method == "none":
        return result
    result.data[:] = 1.0
    if method == "binary":
        return result
    if method == "tfidf":
        row_totals = np.asarray(result.sum(axis=1)).ravel()
        tf_scale = np.divide(1.0, row_totals, out=np.zeros_like(row_totals, dtype=np.float32), where=row_totals > 0)
        document_frequency = np.asarray(result[observed].getnnz(axis=0)).ravel()
        idf = np.log1p(int(np.sum(observed)) / (1.0 + document_frequency)).astype(np.float32)
        result = sparse.diags(tf_scale).dot(result).dot(sparse.diags(idf)).tocsr()
        result.data *= float(tfidf_scale)
        return result
    raise ValueError(f"Unknown ATAC transformation: {method}")


def preprocess(raw: MultimodalData, config: dict) -> tuple[MultimodalData, sparse.csr_matrix, sparse.csr_matrix, dict]:
    """Filter raw targets and create transformed matrices for the two encoders."""

    rna_cfg = config["preprocessing"]["rna"]
    atac_cfg = config["preprocessing"]["atac"]
    rna_keep = select_features(raw.rna, raw.rna_observed, **{k: rna_cfg[k] for k in ("min_cells", "min_fraction", "max_features")})
    atac_keep = select_features(raw.atac, raw.atac_observed, **{k: atac_cfg[k] for k in ("min_cells", "min_fraction", "max_features")})

    filtered = MultimodalData(
        rna=raw.rna[:, rna_keep],
        atac=raw.atac[:, atac_keep],
        rna_observed=raw.rna_observed,
        atac_observed=raw.atac_observed,
        obs=raw.obs,
        rna_feature_names=raw.rna_feature_names[rna_keep],
        atac_feature_names=raw.atac_feature_names[atac_keep],
        cell_ids=raw.cell_ids,
    )
    rna_input = transform_rna(filtered.rna, rna_cfg["input_transform"], rna_cfg["target_sum"])
    atac_input = transform_atac(
        filtered.atac, atac_cfg["input_transform"], atac_cfg["tfidf_scale"], filtered.atac_observed
    )
    summary = {
        "rna_features_before": int(raw.rna.shape[1]),
        "rna_features_after": int(filtered.rna.shape[1]),
        "atac_features_before": int(raw.atac.shape[1]),
        "atac_features_after": int(filtered.atac.shape[1]),
        "rna_feature_indices": rna_keep.tolist(),
        "atac_feature_indices": atac_keep.tolist(),
        "rna_input_transform": rna_cfg["input_transform"],
        "atac_input_transform": atac_cfg["input_transform"],
    }
    return filtered, rna_input, atac_input, summary

