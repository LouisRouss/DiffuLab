# Glossary: terms, notation, papers

> Tier 3. Read when you meet an unfamiliar term, acronym or paper, or when you implement something
> from a paper and need its reference and the matching code location. Add an entry when you
> introduce a new paper or a term with a codebase-specific meaning.

## Codebase vocabulary

| Term | Meaning in DiffuLab |
|---|---|
| **denoiser** | The trained network (`Denoiser` subclass): UNet, MMDiT / DiT, DDT |
| **diffuser** | The `Diffuser` facade that pairs a denoiser with a formulation |
| **modelization** | A diffusion *formulation* (`diffuse/modelizations/`): `Flow`, `GaussianDiffusion`. Same meaning as "formalization" in the README |
| **sampler** | The reverse-process update rule (`Sampler`): Euler, Euler-Maruyama, DDPM, DDIM |
| **vision tower** | A frozen autoencoder used for latent diffusion (`VisionTower`): DC-AE, FLUX.2 VAE |
| **context embedder** | A frozen conditioning encoder (`ContextEmbedder`), e.g. a text encoder |
| `initial_context` | Raw conditioning (e.g. a `list[str]` of prompts) handed to the denoiser, which embeds it with its context embedder |
| `x_context` | An image-like tensor concatenated to `x` on channels (image conditioning) |
| `y` | Class labels, for class-conditional models |
| `p` | Conditioning drop probability. Training: `p_classifier_free_guidance`. Sampling: 0 (conditional) or 1 (unconditional) |
| `simple_dit` / `simple_ddt` | Class-label-only variant, with no text stream |
| `inner_dim` | The single token width of DiT-family denoisers (text is projected to it) |
| **token drop** / `drop_rate` | SPRINT: fraction of image tokens skipped by the deep layers during training |
| **path drop** | SPRINT: replacing the deep path's output with mask tokens, driven by `p` (path-free guidance) |
| **single-stream block** | `MMDiTSingleStreamBlock`: text and image tokens processed as one sequence with shared weights |
| `extra`, `extra_losses`, `extra_args` | Auxiliary-loss inputs (`batch["extra"]`) and the losses that consume them |
| `dst_features` | REPA target ("destination") features, usually precomputed DINO tokens |
| `estimated_x0` | The clean sample predicted at each sampling step |
| `latent_scale`, `latent_bias` | Normalization of VAE latents: the denoiser sees `(z - bias) * scale` |
| `shift` / `step_shift` | Timestep shift `alpha` for flows, applied in training (`draw_timesteps`) and/or sampling (`set_steps`) |
| **MDS** | MosaicML Streaming shard format (`streaming.MDSWriter`, `StreamingDataset`) |
| **AR buckets**, `multiAR` | Aspect-ratio buckets: images grouped by `(h, w)` so a batch has a single resolution |
| **composition root** | `examples/*.py`, where Hydra configs become wired objects |

## Notation (as used in code and docstrings)

| Symbol | Meaning |
|---|---|
| `x0` | Clean data (pixels in [-1, 1] or normalized latents) |
| `eps` | Standard Gaussian noise |
| `t` | Flow time in [0, 1]; `t = 1` is noise. For Gaussian diffusion: an integer index in `[0, steps - 1]` |
| `x_t` | Noisy sample. Flow: `(1 - t) * x0 + t * eps`. DDPM: `sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * eps` |
| `v` | Flow velocity, `eps - x0`. Sampling integrates from `t = 1` down to `t = 0` |
| `beta_t`, `alpha_t = 1 - beta_t`, `alpha_bar_t = prod(alpha)` | DDPM variance schedule |
| `s` | Guidance scale: `pred = pred_u + s * (pred_c - pred_u)` |
| `alpha` (shift) | `t' = alpha * t / (1 + (alpha - 1) * t)` |

## Papers and where they live

| Topic | Reference | Used in |
|---|---|---|
| DDPM | Ho et al., 2020, arXiv 2006.11239 | `gaussian_diffusion.py`, `samplers/gaussian_diffusion/ddpm.py` |
| Improved DDPM (cosine schedule) | Nichol and Dhariwal, 2021, arXiv 2102.09672 | `GaussianDiffusion._get_variance_schedule` |
| DDIM | Song et al., 2020, arXiv 2010.02502 | `samplers/gaussian_diffusion/ddim.py` |
| guided-diffusion code (MIT) | github.com/openai/guided-diffusion | `gaussian_diffusion.py`, `unet.py` (adapted) |
| Flow matching | Lipman et al., 2022, arXiv 2210.02747 | `flow.py` |
| Rectified flow | Liu et al., 2022, arXiv 2209.03003 | `flow.py` (`"rectified_flow"` registry key) |
| Classifier-free guidance | Ho and Salimans, 2022, arXiv 2207.12598 | `one_step_denoise`, `LabelEmbed`, `drop_conditions` |
| Imagen (CFG formula used here) | Saharia et al., 2022, arXiv 2205.11487 | `one_step_denoise` |
| DiT, adaLN-Zero | Peebles and Xie, 2022, arXiv 2212.09748 | `mmdit.py` (`DiTBlock`, `simple_dit`) |
| MMDiT / SD3 (logit-normal t, timestep shift) | Esser et al., 2024, arXiv 2403.03206 | `mmdit.py`, `Flow.draw_timesteps`, `Flow._shift_timestep` |
| RoPE | Su et al., 2021, arXiv 2104.09864 | `networks/utils/nn.py` |
| DDT (decoupled diffusion transformer) | arXiv 2504.05741 | `ddt.py` |
| REPA (representation alignment) | Yu et al., 2024, arXiv 2410.06940 | `training/losses/repa.py`, `networks/repa/` |
| DINOv2 | Oquab et al., 2023, arXiv 2304.07193 | `networks/repa/dinov2.py` |
| DC-AE | Chen et al., 2024, arXiv 2410.10733 | `networks/vision_towers/dc_ae.py` |
| Perceiver Resampler (Flamingo) | Alayrac et al., 2022, arXiv 2204.14198 | `networks/repa/perceiver_resampler.py` (adapted from lucidrains/flamingo-pytorch) |
| Flow-GRPO (SDE sampling of flows for RL) | Liu et al., 2025, arXiv 2505.05470 | the SDE form in `samplers/flow/euler_meruyama.py` |
| Pref-GRPO | arXiv 2508.20751 | `Flow.compute_loss_grpo`, `grpo_trainer.py`, `networks/rewards/grpo.py` |
| SPRINT | arXiv 2510.21986 | `networks/denoisers/sprint.py` (`SprintDiT`) |
| EDM (roadmap) | Karras et al., 2022, arXiv 2206.00364 | not implemented |
| Pretrained tools | Hugging Face model cards: `black-forest-labs/FLUX.2-dev`, `Qwen/Qwen3-VL-2B-Instruct`, `mit-han-lab/dc-ae-f32c32-in-1.0-diffusers` | `configs/vision_tower/`, `configs/embedder/` |

Last verified: 2026-12-13 against `main` @ 68cd78e.
