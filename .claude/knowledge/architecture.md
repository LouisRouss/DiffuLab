# Architecture

> Tier 1. Read when you add a class, touch a shared contract, or work across package boundaries.
> This is the map: the layers, how data flows, who owns which contract, and the key design
> decisions with their rationale. Subsystem detail lives in `subsystems/*.md`.

## Package map (`src/diffulab/`)

```
diffulab/
├── networks/            # nn.Modules only. Leaf layer: imports nothing from the other packages
│   ├── denoisers/       # Denoiser ABC + UNetModel, MMDiT (DiT / MMDiT), DDT, SprintDiT; ModelInput / ModelOutput
│   ├── embedders/       # ContextEmbedder ABC + Qwen, SmolVLM, SD3 (frozen), PrecomputedEmbedder
│   ├── vision_towers/   # VisionTower ABC + DCAE, Flux2VAE (frozen VAEs for latent diffusion)
│   ├── repa/            # REPA ABC + DinoV2, DinoV3 encoders, PerceiverResampler
│   ├── rewards/         # RewardModel ABC + PrefGRPORewardModel (VLM judge)
│   └── utils/           # nn.py: N-D RoPE, RMSNorm / QKNorm, Modulation, LabelEmbed, SwiGLU, ...
├── diffuse/             # The math: forward process, training objective, reverse process
│   ├── diffuser.py      # Diffuser: the facade that users and trainers talk to
│   ├── modelizations/   # Diffusion ABC + Flow (rectified flow), GaussianDiffusion (DDPM family)
│   └── samplers/        # Sampler ABC; flow/{Euler, EulerMaruyama}, gaussian_diffusion/{DDPM, DDIM}
├── training/
│   ├── losses/          # LossFunction ABC + RepaLoss (auxiliary losses)
│   └── trainers/        # Trainer ABC (Accelerate, EMA, wandb, checkpoints) + BaseTrainer, GRPOTrainer
└── datasets/            # BaseDataset + MNIST, CIFAR10, ImageNet (MDS streaming); BatchData
```

Outside the package:

- `configs/`: Hydra config groups.
- `examples/`: the composition roots, where Hydra builds the objects and wires them together.
- `local/`: personal precompute scripts, untracked.
- `tests/`: pytest suites under `tests/unit_tests/`, mirroring `src/diffulab/`, with shared
  test doubles in `tests/fakes.py` (see `testing.md`).

## Layering

```
networks  <-  datasets              (datasets import only the ModelInput* TypedDicts)
    ^
 diffuse  ->  training.losses.common   (only the LossFunction ABC)
    ^
training  ->  datasets, networks, diffuse
    ^
examples      (composition root: Hydra lives here and only here)
```

- `networks/` must not import from `diffuse/`, `training/` or `datasets/`.
- Imports that point "up" a layer and are needed only for annotations go under
  `if TYPE_CHECKING:`. `LossFunction` -> `Denoiser` and `trainers` -> `Diffuser` already do this,
  which is what keeps the import graph acyclic.

## Data flow

### Training step (`BaseTrainer.training_step`)

```
Dataset.__getitem__ -> BatchData{ model_inputs: {x, y | initial_context, ...},
                                  extra:        {x0 | dst_features, ...} }
      |  DataLoader (+ collate_fn for list-valued keys)
      v
Trainer: t = diffuser.draw_timesteps(B); model_inputs["p"] = p_cfg
      v
Diffuser.compute_loss -> Diffusion.compute_loss(denoiser, model_inputs, t, noise, extra_losses, extra)
      |   x_t, noise = add_noise(x, t)                         # writes model_inputs["x"] in place
      |   out: ModelOutput = denoiser(**model_inputs, timesteps=t)
      |   main loss   (flow: |(eps - x0) - v_hat|^2,  DDPM: |eps - eps_hat|^2)
      |   for L in extra_losses: loss_dict[L.name] = L(**batch["extra"])   # e.g. REPA, via a hook
      v
dict[str, Tensor] -> Trainer sums the values -> accelerator.backward -> optimizer.step
                  -> optimizer.zero_grad -> EMA.update     # step and zero_grad act once per accumulation window
```

### Sampling (`Diffuser.generate`)

```
Diffuser.generate(model_inputs, data_shape, guidance_scale)
  '- Diffusion.denoise: x ~ N(0, I) if "x" is absent
       for each (t_curr -> t_prev):
         one_step_denoise:
           pred_c = denoiser(**inputs, p=0)            # conditional
           pred_u = denoiser(**inputs, p=1)            # unconditional, only if guidance_scale > 0
           pred   = pred_u + s * (pred_c - pred_u)     # Imagen-style CFG
           StepResult = sampler.step(...)              # x_prev, estimated_x0, [mean, std, logprob]
  '- SamplingOutput{x, [xt, estimated_x0, xt_mean, xt_std, logprob]}
  '- if a vision tower is set: x = vision_tower.decode(x / latent_scale + latent_bias)
```

## Contracts

| Contract | Defined in | Produced by | Consumed by |
|---|---|---|---|
| `ModelInput` `{x, p?, y?, initial_context?, x_context?}` | `networks/denoisers/common.py` | datasets; the trainer sets `p` | `Denoiser.forward(**...)`, `Diffusion.*` |
| `ModelOutput` `{x, features?, repa_features?}` | same | denoisers | `Diffusion.compute_loss`, `Flow.get_v` |
| `ModelInputGRPO`, `ExtraInputGRPO` | same | GRPO datasets | `GRPOTrainer` |
| `ContextEmbedderOutput` `{embeddings, pooled_embeddings?, attn_mask?}` | `networks/embedders/common.py` | embedders | MMDiT / DDT context path |
| `StepResult` `{x_prev, estimated_x0, x_prev_mean?, x_prev_std?, logprob?}` | `diffuse/samplers/common.py` | samplers | `Diffusion.denoise`, GRPO loss |
| `SamplingOutput` `{x, xt?, estimated_x0?, xt_mean?, xt_std?, logprob?}` | `diffuse/utils.py` | `Diffusion.denoise` | trainers, GRPO, users |
| `BatchData` `{model_inputs, extra?}`, `BatchDataGRPO` | `datasets/base.py` | datasets | trainers |
| Loss dict `dict[str, Tensor]`: `"loss"` + one key per `LossFunction.name` | convention | `Diffusion.compute_loss` | trainers (summed, logged as `train/<key>`) |

## Extension points

| ABC | Location | Implementations | Selected by |
|---|---|---|---|
| `Denoiser` | `networks/denoisers/common.py` | `UNetModel`, `MMDiT`, `DDT`, `SprintDiT` | Hydra `_target_` |
| `Diffusion` | `diffuse/modelizations/diffusion.py` | `Flow`, `GaussianDiffusion` | `Diffuser.model_registry` (`"rectified_flow"`, `"gaussian_diffusion"`) |
| `Sampler` -> `FlowSampler`, `GaussianSampler` | `diffuse/samplers/` | `Euler`, `EulerMaruyama`, `DDPM`, `DDIM` | `<Diffusion subclass>.sampler_registry` |
| `ContextEmbedder` | `networks/embedders/common.py` | `QwenTextEmbedder`, `SmolVLMTextEmbedder`, `SD3TextEmbedder`, `PrecomputedEmbedder` | Hydra `_target_`, injected into the denoiser |
| `VisionTower` | `networks/vision_towers/common.py` | `DCAE`, `Flux2VAE` | Hydra `_target_`, injected into `Diffuser` |
| `REPA` | `networks/repa/common.py` | `DinoV2` (registered), `DinoV3` (present, not registered) | `RepaLoss.encoder_registry` |
| `LossFunction` | `training/losses/common.py` | `RepaLoss` | injected via `Diffuser(extra_losses=[...])` |
| `RewardModel` | `networks/rewards/common.py` | `PrefGRPORewardModel` | passed to `GRPOTrainer.train` |
| `Trainer` | `training/trainers/common.py` | `BaseTrainer`, `GRPOTrainer` | chosen in the example script |
| `BaseDataset` / `Dataset[BatchData]` | `datasets/` | `MNISTDataset`, `CIFAR10Dataset`, `ImageNetLatentREPA`, `ImageNetmultiAR` | Hydra `_target_` |

## Key design decisions

1. **`Diffuser` is a thin facade over `Diffusion`.** Users and trainers never touch the
   formulation directly. Formulations are chosen by string through `model_registry`, which keeps
   configs declarative.
2. **Samplers are separate from formulations.** A `Diffusion` owns the schedule and the model
   call. A `Sampler` owns only the update rule (`set_steps` + `step`). New ODE/SDE solvers
   therefore never touch loss code. Sampler signatures are per family:
   `FlowSampler.step(x_t, v, t_curr, t_prev)` vs `GaussianSampler.step(model_prediction, timesteps, xt)`.
3. **Conditioning dropout lives inside the network.** The `p` key in `ModelInput` is the drop
   probability. `LabelEmbed` has an extra "null" class, and `ContextEmbedder.drop_conditions`
   blanks prompts. One set of weights serves training dropout (`p = p_cfg`) and both CFG branches
   at inference (`p=0` conditional, `p=1` unconditional). This only works when the denoiser was
   built with `classifier_free=True`. `SprintDiT` reuses the same `p` as its path-drop probability,
   so its unconditional branch also skips the deep path.
4. **CFG uses the Imagen formula:** `pred_u + s * (pred_c - pred_u)`. `s = 0` disables guidance
   and skips the second forward pass, and `s = 1` gives the purely conditional prediction.
5. **Latent diffusion happens at the `Diffuser` boundary.** Datasets serve latents that are
   already normalized, `(z - bias) * scale`. Only `generate` decodes, and the denoiser never
   knows whether it works in pixel or latent space. `latent_scale` / `latent_bias` come from the
   `VisionTower`, and the example scripts push them into the dataset.
6. **Auxiliary losses observe the denoiser through forward hooks.** `RepaLoss.set_model` hooks
   `model.layers[alignment_layer - 1]`. This keeps denoiser outputs clean, but it couples the loss
   to a `layers` attribute, which is why `DDT` and `SprintDiT` name their encoder stack
   `layers`. The trainer calls `set_model` again whenever it swaps the EMA model in or out.
7. **Accelerate owns the runtime:** distribution (`split_batches=True`, so the configured batch
   size is global), mixed precision, gradient accumulation, `torch.compile` (dynamo plugin) and
   wandb tracking. EMA comes from `ema_pytorch` and is used for validation and saved separately.
8. **Hydra appears only in the composition root.** `configs/` holds groups (model, diffuser,
   trainer, dataset, dataloader, optimizer, vision_tower, embedder). `examples/*.py` instantiate
   them and wire objects, including cross-object calls like `set_latent_scale` and adding REPA
   projection parameters to the optimizer.
9. **Large datasets are MosaicML Streaming (MDS) shards, enriched offline.** A precompute step
   (`VisionTower.compute_on_dataset`, `REPA.compute_on_dataset`, the scripts in `local/`) writes new
   shards with extra columns (`vision_latents`, `dst_features`, captions, aspect-ratio buckets).
   Training only reads them.
10. **Pretrained models are frozen tools.** VAEs, text encoders, DINO and reward models are set to
    `eval()` and `requires_grad_(False)` at construction and are never optimized. Embedders that
    break tracing are excluded from compilation with `torch._dynamo.disable`.

## Deliberate cross-axis couplings

These are the known places where one axis depends on a specific implementation of another. Don't
add new ones without a reason, and list any you add here.

- **GRPO** (`Flow.compute_loss_grpo`, `GRPOTrainer`) requires `Flow` plus the `EulerMaruyama`
  sampler, because it needs per-step log-probabilities. `Diffuser.compute_loss(grpo=True)` and
  `compute_loss_grpo` assert this.
- **`RepaLoss`** requires the denoiser to expose `.layers` (MMDiT, DDT and SprintDiT do; the
  UNet does not).
- **Validation time-shift** (`BaseTrainer.train(val_step_shift=...)`, `Trainer.log_images`) reads
  and writes `diffuser.diffusion.shift`, which only `Flow` has. It is guarded by an assert on
  `model_type == "rectified_flow"`.

Last verified: 2026-12-13 against `main` @ 68cd78e; the `tests/` entry and the training data flow
against `fix/trainer-accumulation-ema` (base `main` @ b533096).
