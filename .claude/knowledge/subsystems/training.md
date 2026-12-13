# Subsystem: training (`src/diffulab/training/`)

> Tier 2. Read when you touch trainers, the training / validation loop, EMA, checkpointing,
> resuming, `torch.compile`, mixed precision, wandb logging, auxiliary losses or GRPO.

## Trainers (`trainers/`)

### `Trainer` (ABC, `common.py`): the shared runtime

- Builds the `Accelerator`: `split_batches=True` (**the dataloader batch size is the global
  batch**), `mixed_precision` (`"no"`, `"fp16"` or `"bf16"`), `gradient_accumulation_steps`,
  `log_with="wandb"`, and a `TorchDynamoPlugin` when `compile=True`.
- Asserts that `~/.cache/huggingface/accelerate/default_config.yaml` exists (run
  `accelerate config` once per machine).
- Output directory: `save_path / project_name`. The default `save_path` is
  `~/experiments/<timestamp>`. `WANDB_DIR` is placed under it.
- EMA steps are counted in micro-batches: `ema_update_after_step` and `ema_update_every` are
  multiplied by `gradient_accumulation_step`.
- `save_model` writes `denoiser.pt`, `optimizer.pt`, `ema.pt`, `scheduler.pt`, and
  `<LossFunction.name>.pt` for each extra loss. With `compile=True` it strips the `_orig_mod.`
  key prefix.
- `log_images` generates from the first validation batch with `val_steps` steps (and optionally
  `step_shift`), then restores the original steps and shift. It logs captioned samples for text
  conditioning and an image grid otherwise.

### `BaseTrainer`: supervised denoising

For each batch, inside `accelerator.accumulate(denoiser, *extra_losses)` and `autocast()`:
`draw_timesteps` -> `model_inputs["p"] = p_cfg` -> `diffuser.compute_loss(...)` -> sum of all
loss values -> `accelerator.backward` -> `optimizer.step` -> scheduler (if per batch) ->
`ema.update()`.

After each epoch it logs the `train/*` averages, gathered across processes. If a validation
loader exists, it **swaps in the EMA model** (and re-points the extra-loss hooks with
`set_model`), computes the `val/*` losses, logs images (guidance 4 if the denoiser is
classifier-free), restores the training model, and **saves only when the summed validation loss
improves**.

`train(...)` also handles resuming (`denoiser_ckpt`, `optimizer_ckpt`, `ema_ckpt`,
`epoch_start`), freezes the context embedder unless `train_embedder=True`, and forces
`p_classifier_free_guidance = 0` if the denoiser is not `classifier_free`.

### `GRPOTrainer`: RL alignment (Pref-GRPO, arXiv 2508.20751)

- Inputs are `BatchDataGRPO` (`model_inputs.context` holds the text embeddings, `extra.captions`
  the prompts).
- Each step:
  1. Repeat every prompt `n_image_per_prompt` times.
  2. Sample with **Euler-Maruyama**, using `return_intermediates=True` to collect `xt`, `xt_mean`
     and `logprob`.
  3. Score the images with a `RewardModel` and compute advantages.
  4. Call `diffuser.compute_loss(grpo=True, grpo_args={...})` with the sampling output, the
     advantages, `kl_beta`, `eps`, `timestep_fraction` and `guidance_scale`.
- Requires the `Flow` formulation with `sampling_method="euler_maruyama"`. The `prefgrpo` extra
  provides `qwen-vl-utils`.

## Losses (`losses/`)

### The `LossFunction` contract

- `name: str` is the key in the loss dict, the wandb metric suffix (`train/<name>`) and the
  checkpoint filename. It must be unique across `extra_losses`.
- `set_model(denoiser)` is called by the trainer before training and again whenever the EMA
  model is swapped in or out. Attach hooks there, idempotently.
- `forward(**batch["extra"])`: **every extra loss receives every key of `batch["extra"]` as a
  keyword argument.** With more than one extra loss, accept `**kwargs`, or the call fails with a
  `TypeError`.
- The returned value should already be weighted (e.g. `coeff * loss`), because the trainer sums
  the dict without weights.
- Trainable parameters of a loss (e.g. REPA's `proj` and `resampler`) **are not added to the
  optimizer automatically.** The example script adds them, so do the same for any new loss.

### `RepaLoss` (REPA: representation alignment)

- `set_model` registers a forward hook on `model.layers[alignment_layer - 1]` (so
  `alignment_layer=0` hooks the last encoder block) and stores the hooked output in plain dicts
  keyed by `id(model)`. One hook per model; the EMA copy gets its own.
- `forward(x0=None, dst_features=None)` projects the hooked tokens with an MLP (and optionally a
  `PerceiverResampler`), then returns `coeff * (1 - mean cosine similarity)` against the target
  features.
- Target features come either from a live encoder (`load_dino=True`, computed from `x0`) or are
  precomputed (`load_dino=False`, read from `dst_features` in the dataset, with `embedding_dim`
  set to match). Precomputed is the normal path for ImageNet.

## Recipes

### Add an auxiliary loss

1. Create `losses/<name>.py` with a `LossFunction` subclass, a unique `name`, and
   `forward(**kwargs) -> Tensor` (scalar, already weighted).
2. If it needs denoiser internals, attach a hook in `set_model`. Keep the attachment idempotent
   and support re-pointing to the EMA model.
3. Make the dataset provide its inputs under `batch["extra"]`. Collated values are stacked
   tensors; see `data.md` for `collate_fn`.
4. In the example script, pass it to `Diffuser(extra_losses=[...])` and add its parameters to
   the optimizer. Export it from `losses/__init__.py`.
5. Test (`tests/unit_tests/training/losses/test_<name>.py`, see `testing.md` § What to test →
   Auxiliary loss) on CPU with a tiny denoiser: one `diffuser.compute_loss` call yields the new key,
   finite and differentiable and within its bounds. If you hook the model, also test idempotent
   attachment and the swap to a copied model, the way the EMA swap does.

### Change the training loop

This is cross-cutting: `BaseTrainer`, `GRPOTrainer` and every example script depend on it. Read
`architecture.md` and propose the change first. Keep the Accelerate idioms in place: `accumulate`,
`autocast`, `prepare`, `gather` before logging, `is_main_process` for side effects, and
`wait_for_everyone` at the end of each epoch.

## Pitfalls specific to this subsystem

See `reference/gotchas.md`: no checkpoint is written without a validation loader, extra losses
receive every `extra` key, and loss parameters must be added to the optimizer by hand.

Last verified: 2026-12-13 against `main` @ 68cd78e.
