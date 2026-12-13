# Subsystem: data (`src/diffulab/datasets/` + offline precompute)

> Tier 2. Read when you touch datasets, dataloaders, collation, MDS shards, precomputed latents
> or features, captions, or aspect-ratio buckets.

## Contract

A dataset is a `Dataset[BatchData]`. Each item is `{"model_inputs": ModelInput, "extra": {...}}`:

- `model_inputs` is splatted straight into the denoiser, so its keys must be `ModelInput` keys:
  `x`, then `y` *or* `initial_context`, optionally `x_context`. The trainer adds `p`.
- `extra` feeds the auxiliary losses (`x0` and/or `dst_features` for REPA). See the
  `LossFunction` contract in `training.md`.
- **`x` is already normalized:** pixels in [-1, 1], or latents as `(z - bias) * scale`.

## Implementations

| Dataset | Source | Yields |
|---|---|---|
| `MNISTDataset`, `CIFAR10Dataset` (`BaseDataset`) | raw files loaded into memory (`load_data`, `preprocess_image`) | `x` in [-1, 1] as CHW, `y` label |
| `ImageNetLatentREPA` | MDS shards (MosaicML `StreamingDataset`) | `x` = scaled `vision_latents`, `y` label, `extra.x0` or `extra.dst_features` |
| `ImageNetmultiAR` | MDS shards + **aspect-ratio buckets** | `x` = `(latent - bias) * scale`, `initial_context` = caption string, `extra.*` as above |

- Latent datasets need `set_latent_scale(...)` (and `set_latent_bias(...)` for
  `ImageNetmultiAR`), called from the example script with the vision tower's values **before**
  the first `__getitem__`.
- `ImageNetmultiAR` builds a dict `{(h, w): [indices]}` on first use and caches it as a pickle in
  `~/.cache/diffulab/buckets_cache_imagenet_<split>.pickle`. Delete that file if the shards change.
- `MultiARBatchSampler` (in `imagenet.py`) yields single-bucket batches, so a batch never mixes
  resolutions. Use it as `batch_sampler=` together with `collate_fn` from `imagenet.py`, which
  stacks tensors and keeps `initial_context` as a `list[str]`.

## Offline precompute pipeline

Expensive per-image work is done once and written as new MDS columns:

| Stage | Output | Library entry point | Maintainer script (`local/`) |
|---|---|---|---|
| 1. Raw images -> MDS | `image`, `label` / `caption` columns | (none) | `create_dataset.py` |
| 2. Resize to aspect-ratio buckets | resized `image` | (none) | `precompute_buckets.py` |
| 3. VAE latents | `vision_latents` | `VisionTower.compute_on_dataset` | `precompute_flux.py`, `precompute_dcae.py` |
| 4. REPA targets | `dst_features` | `REPA.compute_on_dataset` | `precompute_dinov2.py`, `precompute_dinov3.py` |
| 5. Text embeddings (int8-quantized), consumed by `PrecomputedEmbedder` | embedding columns | (none) | `compute_captions.py` |

The `local/` scripts are the maintainer's personal, untracked, machine-specific tools. Read them
to understand the pipeline. Don't edit them, and don't run them without asking (they are long GPU
jobs over full datasets). Reusable logic belongs in the library's `compute_on_dataset` methods.

## Recipes

### Add a dataset

- **Small, in memory:** subclass `BaseDataset`, implement `load_data` and `preprocess_image`
  (return CHW float32 in [-1, 1]), and keep the default `__getitem__`.
- **Large:** implement `Dataset[BatchData]` over `StreamingDataset` and read precomputed columns.
  Assert on missing columns with a message that names the precompute step to run.
- Export it from `datasets/__init__.py` (and `src/diffulab/__init__.py`), then add
  `configs/dataset/<name>.yaml` with `train` and `val` entries. Paths in configs stay relative
  (`data/...`).
- Test it (`tests/unit_tests/datasets/test_<name>.py`, see `testing.md` § What to test →
  Dataset): item keys, dtypes and value range; collation through a `DataLoader`; and, for
  MDS-backed datasets, a 4-sample shard written to `tmp_path` with `MDSWriter`. Never point tests
  at real data under `data/`.

## Pitfalls specific to this subsystem

See `reference/gotchas.md`: the `ImageNetLatentREPA` key mismatch, the txt-to-img configs pointing
at the wrong dataset class, and no dataset yet yielding precomputed text embeddings (G14).

Last verified: 2026-12-13 against `main` @ 68cd78e.
