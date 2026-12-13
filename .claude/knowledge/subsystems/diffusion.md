# Subsystem: diffusion (`src/diffulab/diffuse/`)

> Tier 2. Read when you touch formulations, samplers, schedules, timestep sampling, guidance or
> the `Diffuser` facade. Read `architecture.md` first if you are new to the codebase.

## Responsibilities

| File | Owns |
|---|---|
| `diffuser.py` | `Diffuser` facade: picks the formulation from `model_registry`, forwards `compute_loss` / `generate` / `set_steps` / `draw_timesteps`, decodes latents when a `VisionTower` is set |
| `modelizations/diffusion.py` | `Diffusion` ABC: `set_steps`, `draw_timesteps`, `add_noise`, `compute_loss`, `one_step_denoise`, `denoise` |
| `modelizations/flow.py` | `Flow`: rectified flow / flow matching, plus the Pref-GRPO loss (`compute_loss_grpo`) |
| `modelizations/gaussian_diffusion.py` | `GaussianDiffusion`: DDPM-family schedules, respacing, epsilon MSE (adapted from OpenAI guided-diffusion, MIT) |
| `modelizations/utils.py` | `space_timesteps`, the respacing helper |
| `samplers/common.py` | `Sampler` ABC, `StepResult` |
| `samplers/flow/` | `FlowSampler` ABC, `Euler` (ODE), `EulerMaruyama` (SDE with log-probs, needed by GRPO; file `euler_meruyama.py`) |
| `samplers/gaussian_diffusion/` | `GaussianSampler` ABC, `DDPM` (mean / variance types), `DDIM` (subclass of `DDPM`) |
| `utils.py` | `SamplingOutput`, `extract_into_tensor` |

## Flow (`Flow`)

- Forward process: `x_t = a(t) * x0 + b(t) * eps` with `a = 1 - t` and `b = t`. `t = 1` is noise.
- Training target: velocity `v = eps - x0`. The loss is the per-sample MSE, averaged over the batch.
- `prediction_type="x"`: the network predicts x0, and the code converts it to v as
  `(x_t - x0_hat) / t`. Training `t` is clamped to `>= 0.05` to keep the division stable. Noise
  prediction is not supported.
- Timestep sampling (`draw_timesteps`): uniform, or **logit-normal** (`logits_normal=True`), then
  optionally **shifted** with `s(alpha, t) = alpha * t / (1 + (alpha - 1) * t)` (`shift=alpha`;
  alpha > 1 favors noisier t).
- Sampling grid (`set_steps`): `linspace(1, 0, n_steps + 1)`, optionally shifted. Only the
  `"linear"` schedule exists. `set_steps(n, shift=...)` **overwrites `self.shift`**, which is also
  used for training-time sampling. The trainer restores it after validation.
- `one_step_denoise` calls `get_v` (the model call), applies CFG, then calls
  `sampler.step(x, v, t_curr, t_prev, **sampler_args)`.
- `compute_loss_grpo`: a PPO-style clipped objective over a random `timestep_fraction` of the
  steps, using the log-probs from `EulerMaruyama`, plus an optional KL term (`kl_beta`). It
  requires a sampling output generated with `return_intermediates=True`.

## Gaussian diffusion (`GaussianDiffusion`)

- Schedules: `"linear"` (Ho et al., rescaled for any number of steps) and `"cosine"` (Nichol and
  Dhariwal), both computed over `training_steps`.
- **Respacing:** `set_steps(n)` with `n != training_steps` keeps a subset of timesteps, recomputes
  the betas, and fills `timestep_map`, so the model always sees the *training* timestep index.
  `self.steps` becomes `n`.
- Objective: epsilon-prediction MSE only. Other parametrizations and learned variance are a
  roadmap item. The `DDPM` sampler already understands `mean_type` / `var_type`, but
  `compute_loss` does not yet.

## Samplers

- A `Sampler` owns only the update rule. `Diffusion.__init__` instantiates
  `sampler_registry[sampling_method](**sampler_parameters)` and calls `sampler.set_steps(...)`
  whenever the schedule changes. Flow passes the timestep list, Gaussian passes the betas.
- The signatures differ per family:
  `FlowSampler.step(x_t, v, t_curr, t_prev, **kw)` and
  `GaussianSampler.step(model_prediction, timesteps, xt, clamp_x, **kw)`. A sampler belongs to
  exactly one family.
- Always return `estimated_x0`, which validation and GRPO use. SDE samplers should also return
  `x_prev_mean`, `x_prev_std` and `logprob` so they can serve RL objectives.
- **Samplers never call the model.** The formulation evaluates the network once per step and
  hands the prediction to `step`.

## Guidance

`p` is set by the formulation, not by the caller: `p=0` for the conditional pass and `p=1` for
the unconditional one. The formula is the Imagen one, `u + s * (c - u)`. `guidance_scale=0`
skips the unconditional pass entirely. Guidance only makes sense if the denoiser was built with
`classifier_free=True` and trained with `p_classifier_free_guidance > 0`.

## Recipes

### Add a sampler (e.g. a stochastic or first-order variant)

1. Create `samplers/flow/<name>.py` (or `samplers/gaussian_diffusion/`) with a subclass of the
   family ABC. Set `name = "<name>"`, implement `set_steps(...)` and `step(...)`, and return a
   `StepResult`.
2. Export it from the family's `__init__.py`.
3. Register it in `Flow.sampler_registry` (or `GaussianDiffusion.sampler_registry`) and extend
   the `Literal[...]` on the `sampling_method` parameter.
4. Test (`tests/unit_tests/diffuse/samplers/<family>/test_<name>.py`, see `testing.md`
   § What to test → Sampler): exactness on an analytic case, the `StepResult` keys, and
   convergence on a toy problem with a known velocity field as the step count grows.

**Second-order or multistep samplers (Heun, DPM-Solver)** need more than one model evaluation per
step, or a history of past predictions. The current contract cannot express that, because samplers
never call the model. This is a contract change: propose a design first (e.g. `one_step_denoise`
passes a `v_fn` callable through `sampler_args`, or the sampler keeps state across `step` calls).

### Add a formulation (e.g. EDM)

1. Create `modelizations/<name>.py` with a `Diffusion` subclass. Implement every abstract method,
   define a `sampler_registry`, and document the time convention (sigma vs t) in the class
   docstring.
2. Register it in `Diffuser.model_registry` under a config-friendly key, and add
   `configs/diffuser/<name>.yaml`.
3. Keep the denoiser contract unchanged. Preconditioning (c_skip, c_out, c_in, c_noise) belongs
   in the formulation, which wraps the `model(**model_inputs, timesteps=...)` call.
4. Return `{"loss": ..., **{L.name: L(**extra_args) for L in extra_losses}}` from `compute_loss`,
   like the others.
5. Test (`tests/unit_tests/diffuse/modelizations/test_<name>.py`, see `testing.md`
   § What to test → Formulation): an oracle denoiser (one that returns the true target) gives zero
   loss, `add_noise` at the extreme times gives data and pure noise respectively, and the
   schedule, guidance and `SamplingOutput` checks. A real training run is a GPU job, so ask
   first.

### Add a loss parametrization to DDPM (roadmap)

Implement it in `GaussianDiffusion.compute_loss`, selected by a constructor flag that matches the
`DDPM` sampler's `mean_type`. The two must agree, or sampling will silently misinterpret the
network's output. Add a test that an oracle denoiser for each parametrization gives zero loss, and
that `DDPM.get_x_start` recovers `x0` from that oracle's output.

## Pitfalls specific to this subsystem

See `reference/gotchas.md`: in-place mutation of `model_inputs`, `space_timesteps(ddim=True)`, and
`shift` being overwritten by `set_steps`.

Last verified: 2026-12-13 against `main` @ 68cd78e.
