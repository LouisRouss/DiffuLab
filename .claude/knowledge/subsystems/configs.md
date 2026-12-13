# Subsystem: configs and experiments (`configs/`, `examples/`)

> Tier 2. Read when you add or modify configs, wire a new component into a run, or are asked
> how to launch training. **Launching a run is a side effect: ask first.**

## Layout

`configs/` is a Hydra tree of **config groups**, each holding interchangeable YAML files:

| Group | Contents | How the example scripts consume it |
|---|---|---|
| `model/` | `unet`, `dit` (-> `MMDiT(simple_dit=True)`), `ddt`, `sprint` (-> `SprintDiT`) | `instantiate(cfg.model[, context_embedder=...])` |
| `diffuser/` | `rectified_flow`, `gaussian_diffusion`: `model_type`, `n_steps`, `sampling_method`, `extra_args` (-> `Diffusion` constructor kwargs) | read field by field into `Diffuser(...)` |
| `trainer/` | `default`: epochs, accumulation, precision, EMA, compile, `val_steps`, ... | read field by field into `BaseTrainer(...)` and `.train(...)` |
| `dataset/` | `mnist`, `cifar10`, `imagenet_repa`, each with `train:` and `val:` | `instantiate(cfg.dataset.train)` |
| `dataloader/` | `default`: `batch_size` (global; see `training.md`), `num_workers`, `pin_memory` | read into `DataLoader(...)` |
| `optimizer/` | `adamw`, `sgd` | `instantiate(cfg.optimizer, params=...)` |
| `vision_tower/` | `dcae`, `flux2` | `instantiate(cfg.vision_tower)` |
| `embedder/` | `qwen`, `precomputed` | `instantiate(cfg.embedder)` |

Top-level experiment files (`configs/train_*.yaml`) pick one entry per group in `defaults:` and
override fields below it (`@package _global_`). Some carry extra top-level blocks, such as
`perceiver_resampler:`. Hydra writes each run's resolved config to
`outputs/<date>/<time>/.hydra/`, which is git-ignored.

## Composition roots (`examples/`)

| Script | Default config | What it wires |
|---|---|---|
| `train_diffusion.py` | `train_mnist_flow_matching` | dataset -> denoiser -> `Diffuser` -> optimizer -> `BaseTrainer` |
| `train_repa.py` | `train_imagenet_flow_matching_repa` | the above, plus `RepaLoss`, a vision tower, the latent scale pushed into the datasets, and REPA parameters added to the optimizer |
| `train_repa_txt_to_img.py` | `train_imagenet_repa_txt_to_img` | the above, plus a text embedder injected into the denoiser, the aspect-ratio bucket sampler with `collate_fn`, and the latent bias |

Config keys reach the code in two ways. With `instantiate`, every YAML key is a constructor
kwarg. Otherwise the example script reads specific fields with `cfg.<group>.get(...)`. **A new
trainer or diffuser key does nothing until the example script passes it through.**

## Checking configs without running anything

```bash
uv run python examples/train_diffusion.py --cfg job                            # print the composed config
uv run python examples/train_diffusion.py --config-name train_mnist_ddpm --cfg job
```

`--cfg job` composes and prints the config, then exits: no training, no `outputs/` directory.
Use it to check every config change.

## Running (only when the user asks)

```bash
accelerate config                       # once per machine; the trainer asserts on it
uv run accelerate launch examples/train_diffusion.py                              # default config
uv run accelerate launch examples/train_diffusion.py --config-name train_mnist_ddpm \
    trainer.n_epoch=5 dataloader.batch_size=64                                    # Hydra overrides
```

wandb must be logged in, or set `WANDB_MODE=offline`. Datasets are expected under `data/`,
relative to the working directory, unless `dataset.train.data_path=...` (and `val`) override it.

## Recipes

### Expose a new component to configs

1. Add `configs/<group>/<name>.yaml` with `_target_: diffulab.<public path>` and constructor
   kwargs only.
2. If the component needs wiring (injection, `set_*` calls, extra optimizer parameters), do it in
   the example script, not in the library.
3. Add or adjust a `configs/train_<experiment>.yaml` that selects it.
4. Check with `--cfg job` that every key resolves. Then type-check the example script with
   `uv run basedpyright`, and make sure the config-composition test (`testing.md`
   § What to test → Configs) covers the new file.

### Add a new experiment

Copy the closest `train_*.yaml`, change `defaults:` and the overrides, and fix the first-line
comment (several files still say `train_cifar10_flow_matching.yaml`). Select it with
`--config-name` rather than editing the script's default.

## Pitfalls specific to this subsystem

See `reference/gotchas.md`: `train_imagenet_repa_txt_to_img.yaml` selects a dataset class that
`train_repa_txt_to_img.py` cannot use (G7), and `train_imagenet_repa_txt_to_img_sprint.yaml` has no
working pipeline on `main` yet (G14).

Last verified: 2026-12-13 against `main` @ 68cd78e.
