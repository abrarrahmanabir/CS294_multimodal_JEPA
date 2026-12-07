# multimodal_jepa

Run these commands from the repository root, in this order. Each command is one physical line and contains no machine-specific path.

```text
python -m pip install -e ".[dev,notebook]"
python -c "import os,subprocess,sys; env=os.environ.copy(); env.update({'PYTHONHASHSEED':'42','CUBLAS_WORKSPACE_CONFIG':':4096:8','NUMBA_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1','PYTEST_DISABLE_PLUGIN_AUTOLOAD':'1'}); raise SystemExit(subprocess.call([sys.executable,'-m','pytest','-q'],env=env))"
python -c "import os,subprocess,sys; env=os.environ.copy(); env.update({'PYTHONHASHSEED':'42','CUBLAS_WORKSPACE_CONFIG':':4096:8','NUMBA_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1'}); raise SystemExit(subprocess.call([sys.executable,'-m','jupyter','lab','multimodal_jepa_pbmc.ipynb'],env=env))"
python -c "import os,subprocess,sys; env=os.environ.copy(); env.update({'PYTHONHASHSEED':'42','CUBLAS_WORKSPACE_CONFIG':':4096:8','NUMBA_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1'}); raise SystemExit(subprocess.call([sys.executable,'-m','jupyter','lab','multimodal_jepa_dogma.ipynb'],env=env))"
```

The first command installs the package, development tools, and notebook dependencies into the currently active Python environment. The second runs the deterministic synthetic-data test suite. The third opens PBMC JEPA and the fourth opens DOGMA JEPA; the dataset notebooks are independent, so run only the desired notebook from top to bottom. The first two commands do not train real data.

## PBMC notebook

`multimodal_jepa_pbmc.ipynb` reads `configs/pbmc_jepa.json`. That configuration expects the combined PBMC file at `pbmc10x_adata_r1.h5ad/pbmc10x_adata_r1.h5ad`, relative to the repository root, and writes its automatic checkpoint artifacts to `checkpoints/pbmc_jepa`. Change the JSON paths if the files are arranged differently; no Python code needs to change.

The notebook reproduces the MultiVI PBMC evaluations: the two-panel modality UMAP, held-out bidirectional RNA-ATAC Recall@10 and median rank, and normalized same-modality enrichment at k=100. It additionally evaluates frozen latent prediction for RNA feature subsets, ATAC feature subsets, and both cross-modal directions, plus held-out paired alignment and anti-collapse diagnostics. Only the trained JEPA checkpoint and its reproducibility artifacts are persisted. Metrics stay in the notebook, and the only figure format is inline PNG.

## DOGMA notebook

`multimodal_jepa_dogma.ipynb` reads `configs/dogma_jepa.json`. That configuration expects `dogma_all_genes_cells.h5ad/dogma_all_genes_cells.h5ad` relative to the repository root and writes checkpoint artifacts to `checkpoints/dogma_jepa`. The notebook scans the backed source in configured 1,000-cell chunks, applies the paper's 1% detection rule before materialization, removes protein, and persists `source_feature_indices.npy` with the checkpoint. The package then records its usual resolved config, exact split indices, source checksum, processed-data signature, software, and hardware metadata.

The DOGMA notebook reproduces the MultiVI three-panel batch/condition/labeled-cell-type UMAP; DIG/LLL inverse-Simpson mixing overall and by condition; labeled-LLL macro-F1, ARI, and NMI; cross-batch condition balanced accuracy and AUROC; and held-out RNA Spearman plus ATAC micro-AUPRC on seeded 2,000-feature subsets. JEPA extras are the same frozen within-modality and cross-modal latent probes, paired alignment, effective rank, and SIGReg diagnostics used in PBMC. Metrics remain in the notebook and plots are inline PNG only.

## Purpose and model

`multimodal_jepa` is a portable PyTorch package for RNA and chromatin-accessibility data. It contains separate RNA and ATAC encoders followed by one shared encoder. For paired cells, the two shared representations are aligned with mean-squared error. SIGReg discourages representational collapse. The joint representation is the mean of the available modality representations, so paired, RNA-only, and ATAC-only cells are supported. A shared decoder trunk feeds an RNA head and an ATAC head.

The default RNA reconstruction likelihood is negative binomial and the default ATAC likelihood is Bernoulli. Decoder batch conditioning and an adversarial batch classifier are separately configurable. This implementation intentionally does not add an EMA teacher, stop-gradient branch, or masked gene/peak prediction task.

## Notebook-facing API

For file-backed data:

```python
from multimodal_jepa import MultimodalJEPAExperiment

experiment = MultimodalJEPAExperiment.from_config("path/to/config.json")
model = experiment.train_or_load()
joint = experiment.get_embeddings("joint", split="test")
```

For an in-memory dataset, construct a generic container and set `data.format` to `programmatic`:

```python
from multimodal_jepa import MultimodalData, MultimodalJEPAExperiment

raw = MultimodalData.from_matrices(
    rna_counts,
    atac_counts,
    rna_observed=rna_observed,
    atac_observed=atac_observed,
    obs=cell_metadata,
    rna_feature_names=gene_names,
    atac_feature_names=peak_names,
    cell_ids=cell_ids,
)
experiment = MultimodalJEPAExperiment.from_config("path/to/config.json", raw=raw)
model = experiment.train_or_load()
```

`get_embeddings` accepts `joint`, `rna`, or `atac` and `all`, `train`, `validation`, or `test`. Modality-specific calls omit cells missing that modality by default and return the retained row indices and cell IDs with the matrix.

## Input contracts

Copy `multimodal_jepa/config.example.json` and edit the copy. Relative data and checkpoint paths are resolved relative to that JSON file, not the current working directory.

- `data.format: "anndata_combined"`: one `.h5ad` matrix whose `var` column identified by `data.combined.feature_modality_key` separates gene and peak columns. Configure both corresponding feature values. Each modality uses its configured layer, or `X` when its layer is null.
- `data.format: "mudata"`: one `.h5mu` object. Configure the RNA and ATAC modality names and optional layers. Modalities may contain different cell subsets; they are aligned through global and modality-specific `obs_names`.
- `data.format: "programmatic"`: pass a `MultimodalData` object. This has no file path and makes no AnnData/MuData assumptions.

RNA and ATAC matrices must be nonnegative. Missing modalities use explicit boolean masks; zero rows are only an inference fallback when configured. Cell IDs and feature names must be unique after loading. The package never assumes PBMC, DOGMA, a particular label column, a fixed feature count, a filesystem layout, a conda environment, or a GPU model.

## Configuration parameters

- `data`: input format/path, backed reading, modality/layer names, combined-AnnData feature labels, availability-mask columns/accepted values, batch column, and cell-ID column.
- `preprocessing`: backed scan chunk size, detection filtering, optional maximum features, RNA encoder transform (`none`, `log1p`, or library-normalized `log1p`), and ATAC transform (`none`, `binary`, or TF-IDF). Raw filtered RNA counts and binarized ATAC values remain reconstruction targets.
- `split`: train/validation/test fractions, optional non-overlapping group column, and optional stratification columns. Modality availability is always included in cell-level stratification. Seed 42 is used by default; overlap and complete coverage are checked.
- `model`: every hidden width, latent dimension, activation, normalization, dropout, decoder batch conditioning, and adversarial batch-removal option.
- `loss`: every objective weight, reconstruction likelihood, and SIGReg quadrature setting.
- `training`: seed, device (`auto`, `cpu`, `cuda`, or a valid PyTorch device), deterministic mode, epoch ceiling, batch size, workers, threads, pinning, optimizer, learning rate, weight decay, gradient clipping, precision, and early stopping. `epochs` is a ceiling when early stopping is enabled.
- `checkpoint`: directory, filename, automatic resume behavior, and explicit overwrite behavior.

## Automatic checkpoint behavior and outputs

`train_or_load()` makes the decision automatically:

- If the expected checkpoint exists and `resume_if_exists` is true, it validates the processed data signature, batch categories, and model/preprocessing configuration, then loads it without training.
- If it does not exist, it trains, saves the best validation model, discards that in-memory instance, and reloads the saved checkpoint before returning.
- If the directory is nonempty but the expected checkpoint is absent, it stops unless `overwrite` is explicitly true.
- If a checkpoint exists while both resume and overwrite are false, it stops. A checkpoint is never silently replaced.

The configured output directory contains `model.pt`, `resolved_config.json`, `split_indices.npz`, and `metadata.json`. Metadata records the input-file SHA-256 when file-backed, a processed-data content signature, seed, preprocessing, software versions, hardware details, and determinism-related environment. The split archive preserves the exact mutually exclusive train, validation, and test indices.

No plots are produced by the package. A later notebook may visualize embeddings; project plots should be saved as PNG only.
