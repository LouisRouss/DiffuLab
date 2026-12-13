# Gotchas: verified sharp edges

> Tier 3. Read this **first when debugging**, and before editing any file listed below. Every
> entry was confirmed in the code at `main` @ 68cd78e (2026-12-13); G15 to G19 on
> `fix/trainer-accumulation-ema` (base `main` @ b533096). Line numbers drift, so re-check before
> relying on them.
>
> Rules: fix an entry only when your task is about it, otherwise report it (non-negotiable #7).
> Tests that hit an entry assert the correct behavior and are marked
> `@pytest.mark.xfail(strict=True, reason="gotchas G<n>: ...")` (`testing.md` § Known bugs). Fix
> an entry with its regression test first, then delete the entry and the xfail marker in the same
> change. Add an entry only after confirming it in the code, with the file, the line and a
> one-line cause.

## Silent wrong behavior (most dangerous)

### G1. `compute_loss` and `denoise` overwrite `model_inputs["x"]`
- **Where:** `Flow.compute_loss`, `GaussianDiffusion.compute_loss`, and `denoise` in both
  (`diffuse/modelizations/`).
- **Symptom:** Reusing a batch dict after `compute_loss` gives you noised `x_t` instead of data.
  Reusing it for a second `generate` starts from the previous sample.
- **Cause:** In-place writes to avoid copies (documented in the `denoise` docstrings).
- **Do:** Pass a fresh dict (`{**batch["model_inputs"]}`) when you need the original afterwards.
  `Trainer.log_images` pops `"x"` before generating for this reason.

### G2. `diffuser.set_steps(n)` silently disables the training-time shift (flow)
- **Where:** `Flow.set_steps` assigns `self.shift = shift` (`flow.py:124`), and `draw_timesteps`
  reads the same attribute.
- **Symptom:** After a call without `shift=`, training timesteps are no longer shifted.
- **Do:** Save `diffuser.diffusion.shift` and pass it back, as `Trainer.log_images` does.

### G3. `MMDiT(intermediate_features=True)` never returns features
- **Where:** `networks/denoisers/mmdit.py:842-849` and `892-899`.
- **Cause:** `features = [] if intermediate_features else None`, then `if features:`. An empty
  list is falsy, so nothing is ever appended. `ddt.py` and `sprint.py` correctly use `is not None`.
- **Impact:** REPA is unaffected, because it uses forward hooks. Anything that reads
  `ModelOutput["features"]` from MMDiT gets nothing.

### G4. No checkpoint is ever written without a validation loader
- **Where:** `BaseTrainer.train`: `save_model` (`base_trainer.py:423`) is only called inside
  `if val_dataloader is not None:` (line 368), and only when the validation loss improves.
  `GRPOTrainer.train` does the same (`grpo_trainer.py:600` and `656`).
- **Do:** Always pass a validation loader, or add explicit saving if the task calls for it.

### G5. Extra-loss parameters are not optimized unless the script adds them
- **Where:** Composition roots. `examples/train_repa.py` adds `repa_loss.proj` and `.resampler`,
  but `examples/train_repa_txt_to_img.py` adds only `repa_loss.proj`.
- **Symptom:** Enabling `perceiver_resampler.use_resampler` in the txt-to-img run leaves the
  resampler at its random initialization.

### G15. The GRPO loss only works with one prompt per batch
- **Where:** `Flow.compute_loss_grpo` (`flow.py:367-369`). `advantages` has shape `(B,)`, but
  `prob_ratios` has the per-element shape `(B, C, H, W)` of the Euler-Maruyama `logprob`, so
  `advantages * prob_ratios` broadcasts the advantages along the image width.
- **Symptom:** A `RuntimeError` when a mini-batch holds several images and `B != W`, and silently
  misplaced advantages when `B == W`. `GRPOTrainer` cuts its mini-batches to the size of the
  prompt batch, so GRPO only runs on batches of one prompt.
- **Test:** `tests/unit_tests/diffuse/modelizations/test_flow.py` (strict xfail).

### G18. GRPO keeps an arbitrary checkpoint
- **Where:** `GRPOTrainer.train` saves when the summed `val/*` loss improves
  (`grpo_trainer.py:656`).
- **Cause:** The GRPO validation loss is about 0 whatever the model. The images come from the
  current policy, so the probability ratio is 1; the advantages are standardized to mean 0 per
  prompt; and the KL term compares the model with itself.
- **Symptom:** The first validation always saves, and later ones save on numerical noise. A reward
  metric would be needed to select checkpoints; the trainer only sees standardized advantages.

### G19. Resuming restarts the LR schedule and the extra losses
- **Where:** `Trainer.save_model` writes `scheduler.pt` and `<LossFunction.name>.pt`, but neither
  `train` method can load them, and no checkpoint records its epoch.
- **Symptom:** A resumed run restarts the scheduler and the REPA projection head from scratch
  unless the script loads them. `epoch_start` must be passed by hand (it also sets the EMA step
  count), and because checkpoints are only written when the validation loss improves (G4), the
  last one may predate the last epoch.

## Crashes

### G6. `ImageNetLatentREPA` asserts the wrong column name
- **Where:** `datasets/imagenet.py:65` asserts `"latent" in sample`, but line 68 reads
  `sample["vision_latents"]`, which is the column `VisionTower.compute_on_dataset` writes.
- **Symptom:** An `AssertionError` on correctly precomputed shards.

### G7. `train_imagenet_repa_txt_to_img.yaml` selects a dataset class the script can't use
- **Where:** The config selects `dataset: imagenet_repa` (-> `ImageNetLatentREPA`), but
  `examples/train_repa_txt_to_img.py` calls `set_latent_bias` and builds `MultiARBatchSampler`,
  both of which need `ImageNetmultiAR`.
- **Do:** Override `dataset.train._target_=diffulab.datasets.ImageNetmultiAR` (and `val`), or add
  a dedicated dataset config.

### G8. `UNetModel` can't take text context through `Diffuser`
- **Where:** `UNetModel.forward` names the kwarg `context` (`unet.py:752`), while `ModelInput`
  and the `Diffusion` classes pass `initial_context`.
- **Symptom:** `TypeError: unexpected keyword argument 'initial_context'`. Label conditioning
  (`y`) works.

### G9. DDIM respacing to fewer steps raises
- **Where:** `space_timesteps(..., ddim=True)` in `diffuse/modelizations/utils.py:31`. The `raise`
  sits inside the `for` loop, so it fires on the first iteration unless
  `section_counts == num_timesteps`.
- **Symptom:** `GaussianDiffusion(sampling_method="ddim").set_steps(n < training_steps)` fails
  with "cannot create exactly ... steps".

### G10. Guidance on a non-classifier-free denoiser asserts
- **Where:** `one_step_denoise` (both formulations) passes `p=1` when `guidance_scale > 0`.
  MMDiT and DDT assert `classifier_free` when `p > 0`.
- **Do:** Use `guidance_scale=0` for denoisers built with `classifier_free=False`. The trainer
  already does this for validation images.

### G11. Two extra losses with different inputs raise `TypeError`
- **Where:** `compute_loss` calls `extra_loss(**extra_args)` with **all** keys of
  `batch["extra"]` for every loss.
- **Do:** Give new losses a `forward(..., **kwargs)` signature.

### G14. The SPRINT text-to-image config can't run from `main` as-is
- **Where:** `configs/train_imagenet_repa_txt_to_img_sprint.yaml` selects `embedder: precomputed`,
  whose `path_null_embedding` is a placeholder (`/path/to/null_embedding.pt`).
  `PrecomputedEmbedder` expects `initial_context` to be a `ContextEmbedderOutput`, but
  `ImageNetmultiAR` yields caption strings, and no example script on `main` wires this config. It
  also inherits G7's dataset selection.
- **Do:** treat it as work in progress. Ask the maintainer before building the missing dataset or
  script, which may exist locally.

### G16. GRPO can't drive MMDiT, DDT or SprintDiT
- **Where:** `ModelInputGRPO` (`networks/denoisers/common.py:25`) keys the text embeddings
  `context`, and `Flow.denoise` and `compute_loss_grpo` pass that key to the denoiser as a keyword.
  `MMDiT`, `DDT` and `SprintDiT` take `initial_context`; only `UNetModel` takes `context` (G8).
- **Symptom:** `TypeError: MMDiT.forward() got an unexpected keyword argument 'context'` at the
  first sampling step.
- **Test:** `test_grpo_trainer.py::TestGRPOTrainerSampling` (strict xfail).

### G17. `PrefGRPORewardModel` rejects every caption list
- **Where:** `networks/rewards/grpo.py`. `forward` asserts one caption per prompt (line 506), but
  its docstring, and `compute_pairwise_advantages` (line 382), which receives the same list, want
  one per image. Line 390 also zips the `P * n(n-1)/2` image pairs with the `P * n` captions.
- **Symptom:** An `AssertionError` whenever `n_image_per_prompt > 1`. Behind it, pairs get another
  image's caption unless `n = 3` (which matters with several prompts), and for `n >= 4` the `zip`
  drops every pair past the first `P * n`.
- **Note:** `GRPOTrainer` passes one caption per image, as `forward` documents.
- **Test:** `tests/unit_tests/networks/rewards/test_grpo.py` (strict xfail).

## Tooling

### G12. The declared Python floor is wrong
`pyproject.toml` says `requires-python >= 3.10`, but `typing.NotRequired` (used in 24 places)
needs 3.11. Treat 3.11 as the floor, and 3.13 as the development interpreter.

### G13. The CI path filter misses some changes
- **Where:** `.github/workflows/ci.yaml` filters on `src/**`, `tests/**`, `scripts/**` and
  `.github/workflows/ci.yml` (but the file is `ci.yaml`).
- **Effect:** Changes to only `examples/` or the CI file itself skip format, lint and typecheck
  in CI, so run them locally.

Last verified: 2026-12-13 against `main` @ 68cd78e; G4 and G15 to G19 against
`fix/trainer-accumulation-ema` (base `main` @ b533096).
