"""Portable AnnData, MuData, and programmatic data adapters."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from ..config import Config
from .containers import MultimodalData, PreparedData, as_csr_float32
from .preprocessing import preprocess
from .splitting import create_splits


def _matrix_from_adata(adata: Any, layer: str | None) -> sparse.csr_matrix:
    if layer is not None:
        if layer not in adata.layers:
            raise KeyError(f"Configured layer {layer!r} is not present.")
        return as_csr_float32(adata.layers[layer])
    return as_csr_float32(adata.X)


def _make_unique(values: Any) -> np.ndarray:
    seen: dict[str, int] = {}
    result: list[str] = []
    for value in np.asarray(values, dtype=str):
        count = seen.get(value, 0)
        result.append(value if count == 0 else f"{value}-{count}")
        seen[value] = count + 1
    return np.asarray(result, dtype=str)


def _configured_mask(obs: pd.DataFrame, key: str | None, values: Any, fallback: np.ndarray) -> np.ndarray:
    if key is None:
        return fallback.astype(bool, copy=False)
    if key not in obs.columns:
        raise KeyError(f"Configured availability column {key!r} is not present in obs.")
    column = obs[key]
    if values is None:
        if pd.api.types.is_bool_dtype(column):
            return column.fillna(False).to_numpy(dtype=bool)
        raise ValueError(f"availability values are required because obs[{key!r}] is not boolean.")
    accepted = values if isinstance(values, list) else [values]
    return column.isin(accepted).to_numpy(dtype=bool)


def _cell_ids(obs: pd.DataFrame, index: Any, key: str | None) -> np.ndarray:
    if key is None:
        return _make_unique(index)
    if key not in obs.columns:
        raise KeyError(f"Configured cell ID column {key!r} is not present in obs.")
    return _make_unique(obs[key].astype(str).to_numpy())


def _add_batch_codes(raw: MultimodalData, batch_key: str | None) -> tuple[np.ndarray, list[str]]:
    if batch_key is None:
        categories = ["batch_0"]
        codes = np.zeros(raw.n_cells, dtype=np.int64)
    else:
        if batch_key not in raw.obs.columns:
            raise KeyError(f"Configured batch column {batch_key!r} is not present in obs.")
        categorical = pd.Categorical(raw.obs[batch_key].astype(object).where(raw.obs[batch_key].notna(), "__missing__").astype(str))
        categories = [str(value) for value in categorical.categories]
        codes = categorical.codes.astype(np.int64)
    raw.obs["_mmj_batch_code"] = codes
    return codes, categories


def _load_anndata_combined(config: Config) -> MultimodalData:
    try:
        import anndata as ad
    except ImportError as error:
        raise ImportError("Loading anndata_combined data requires the 'anndata' package.") from error

    path = config.resolve_path(config["data"]["path"])
    backed = "r" if config["data"]["backed"] else None
    adata = ad.read_h5ad(path, backed=backed)
    if backed is not None:
        adata = adata.to_memory()
    data_cfg = config["data"]
    combined = data_cfg["combined"]
    key = combined["feature_modality_key"]
    if key not in adata.var.columns:
        raise KeyError(f"Configured feature modality column {key!r} is not present in var.")
    labels = adata.var[key].astype(str).to_numpy()
    rna_columns = labels == str(combined["rna_feature_value"])
    atac_columns = labels == str(combined["atac_feature_value"])
    if not rna_columns.any() or not atac_columns.any():
        raise ValueError("Configured RNA or ATAC feature labels selected zero columns.")
    rna_matrix = _matrix_from_adata(adata, data_cfg["rna_layer"])
    atac_matrix = _matrix_from_adata(adata, data_cfg["atac_layer"])
    obs = adata.obs.copy()
    availability = data_cfg["availability"]
    infer = bool(availability["infer_from_nonzero"])
    rna_fallback = np.asarray(rna_matrix[:, rna_columns].getnnz(axis=1)).ravel() > 0 if infer else np.ones(adata.n_obs, bool)
    atac_fallback = np.asarray(atac_matrix[:, atac_columns].getnnz(axis=1)).ravel() > 0 if infer else np.ones(adata.n_obs, bool)
    return MultimodalData(
        rna=rna_matrix[:, rna_columns],
        atac=atac_matrix[:, atac_columns],
        rna_observed=_configured_mask(obs, availability["rna_observed_key"], availability["rna_observed_values"], rna_fallback),
        atac_observed=_configured_mask(obs, availability["atac_observed_key"], availability["atac_observed_values"], atac_fallback),
        obs=obs,
        rna_feature_names=_make_unique(adata.var_names[rna_columns]),
        atac_feature_names=_make_unique(adata.var_names[atac_columns]),
        cell_ids=_cell_ids(obs, adata.obs_names, data_cfg["cell_id_key"]),
    )


def _align_modality(adata: Any, global_ids: np.ndarray, layer: str | None) -> tuple[sparse.csr_matrix, np.ndarray]:
    local_ids = np.asarray(adata.obs_names, dtype=str)
    if len(set(local_ids.tolist())) != local_ids.size:
        raise ValueError("Modality-specific obs_names must be unique.")
    lookup = {value: i for i, value in enumerate(global_ids.tolist())}
    unknown = set(local_ids.tolist()) - set(lookup)
    if unknown:
        raise ValueError(f"A modality contains {len(unknown)} cell IDs absent from the MuData global index.")
    source = _matrix_from_adata(adata, layer).tocoo()
    row_map = np.asarray([lookup[value] for value in local_ids], dtype=np.int64)
    aligned = sparse.coo_matrix(
        (source.data, (row_map[source.row], source.col)), shape=(global_ids.size, source.shape[1]), dtype=np.float32
    ).tocsr()
    observed = np.zeros(global_ids.size, dtype=bool)
    observed[row_map] = True
    return aligned, observed


def _load_mudata(config: Config) -> MultimodalData:
    try:
        import mudata as mu
    except ImportError as error:
        raise ImportError("Loading mudata data requires the 'mudata' package.") from error

    path = config.resolve_path(config["data"]["path"])
    mdata = mu.read_h5mu(path, backed="r" if config["data"]["backed"] else None)
    if hasattr(mdata, "to_memory"):
        mdata = mdata.to_memory()
    cfg = config["data"]
    for name in (cfg["rna_modality"], cfg["atac_modality"]):
        if name not in mdata.mod:
            raise KeyError(f"Configured modality {name!r} is not present in MuData.mod.")
    obs = mdata.obs.copy()
    global_ids = np.asarray(mdata.obs_names, dtype=str)
    if len(set(global_ids.tolist())) != global_ids.size:
        raise ValueError("MuData global obs_names must be unique.")
    rna_adata = mdata.mod[cfg["rna_modality"]]
    atac_adata = mdata.mod[cfg["atac_modality"]]
    rna, rna_membership = _align_modality(rna_adata, global_ids, cfg["rna_layer"])
    atac, atac_membership = _align_modality(atac_adata, global_ids, cfg["atac_layer"])
    availability = cfg["availability"]
    return MultimodalData(
        rna=rna,
        atac=atac,
        rna_observed=_configured_mask(obs, availability["rna_observed_key"], availability["rna_observed_values"], rna_membership),
        atac_observed=_configured_mask(obs, availability["atac_observed_key"], availability["atac_observed_values"], atac_membership),
        obs=obs,
        rna_feature_names=_make_unique(rna_adata.var_names),
        atac_feature_names=_make_unique(atac_adata.var_names),
        cell_ids=_cell_ids(obs, global_ids, cfg["cell_id_key"]),
    )


def prepare_data(config: Config, raw: MultimodalData | None = None) -> PreparedData:
    """Load/validate data, preprocess features, and create fixed deterministic splits."""

    data_format = config["data"]["format"]
    if data_format == "programmatic":
        if raw is None:
            raise ValueError("raw=MultimodalData(...) is required for data.format='programmatic'.")
        source = raw
    else:
        if raw is not None:
            raise ValueError("raw may only be supplied when data.format='programmatic'.")
        source = _load_anndata_combined(config) if data_format == "anndata_combined" else _load_mudata(config)
    batch_codes, categories = _add_batch_codes(source, config["data"]["batch_key"])
    if config["loss"]["rna_likelihood"] in {"negative_binomial", "poisson"}:
        values = source.rna.data
        if not np.all(np.isclose(values, np.rint(values), rtol=0.0, atol=1e-5)):
            raise ValueError("The configured RNA count likelihood requires integer-valued raw RNA counts.")
    filtered, rna_input, atac_input, summary = preprocess(source, config.values)
    splits = create_splits(filtered, config.values, int(config["training"]["seed"]))
    return PreparedData(
        raw=filtered,
        rna_input=rna_input,
        atac_input=atac_input,
        splits=splits,
        batch_codes=batch_codes,
        batch_categories=categories,
        preprocessing_summary=summary,
    )
