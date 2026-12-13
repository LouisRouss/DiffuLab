# Philosophy

> Tier 1. Read this when you face a design decision: a new abstraction, a refactor, the shape of
> an API, or "flag or new class?". It explains why the code looks the way it does, so your changes
> fit and you don't "fix" deliberate choices. The rules themselves are in `constraints.md`.

## What DiffuLab is for

DiffuLab exists to **understand and experiment with diffusion models by building them from
scratch**. The README states the goal: "Easily Train Diffusion Models from Scratch". Papers are
re-implemented, not wrapped. For example, `mmdit.py` is "Recoded from scratch" from the SD3 paper,
and `ddt.py`, `flow.py` and `gaussian_diffusion.py` cite the work they implement. The model being
trained is always DiffuLab code. Third-party pretrained models appear only as **frozen tools**
around it: VAEs, text encoders, DINO and reward VLMs.

-> When you add a method from a paper, implement its core in-repo, cite the paper in the
docstring, and follow its notation so a reader can check the code against the equations.

## Principles

### 1. Three orthogonal axes

The README names the building blocks: **architecture** (UNet, DiT / MMDiT, DDT), **formalization**
(rectified flow, DDPM) and **sampler** (Euler, Euler-Maruyama, DDPM, DDIM). The **trainer** is a
fourth axis. The goal is that any denoiser works with any formulation, and any sampler works with
every formulation of its family.

-> A feature belongs to exactly one axis. If it needs to know about another axis, it goes through
a contract (TypedDict / ABC), not through `isinstance` checks or extra arguments threaded through
every layer. The existing exceptions are deliberate and listed in `architecture.md`
§ Deliberate cross-axis couplings.

### 2. Composition over configuration

Objects are built explicitly and injected:
`Diffuser(denoiser, vision_tower=..., extra_losses=[...])`. Hydra instantiates leaf objects in
`examples/*.py`, the composition root. The library itself has never heard of Hydra.

-> Library constructors take plain, typed keyword arguments, never a config object. If a run needs
new wiring, change the example script, not the library.

### 3. Contracts are typed dictionaries

Data crossing module boundaries is a `TypedDict`: `ModelInput`, `ModelOutput`, `StepResult`,
`SamplingOutput`, `BatchData`. Pyright checks the keys, and the same dict can be splatted
straight into `forward(**model_inputs)`. That is how a new conditioning signal reaches every
denoiser without changing the Diffusion classes.

-> Extend a contract by adding a `NotRequired` key. Never pass bare tuples or positional bundles
across a module boundary.

### 4. Types are documentation

basedpyright runs in strict mode and jaxtyping annotates tensor shapes
(`Float[Tensor, "batch_size seq_len dim"]`). In research code most bugs are shape and semantics
bugs, and the annotations are the cheapest documentation of both.

-> New code is fully typed. A `# type: ignore` marks a third-party boundary, not a shortcut.

### 5. Docstrings are the documentation

There is no documentation site. Classes and public methods carry long Google-style docstrings
with Args, Returns, Notes, References and sometimes Examples, and these are what users read.

-> Write the docstring you would want to read when coming back to the code six months later.
Explain *why* and give the equation, not just the argument names.

### 6. Readable first, fast where it counts

Clarity wins by default. Performance is taken seriously at a few known hot spots: attention goes
through `scaled_dot_product_attention` (flash kernels), and there is gradient checkpointing,
`torch.compile` through Accelerate's dynamo plugin, bf16 autocast and EMA. The heaviest cost is
moved **offline**: VAE latents, DINO features, text embeddings and aspect-ratio buckets are
precomputed into MosaicML shards, so the training loop stays simple.

-> Prefer precomputing over adding an expensive online module to the training step. Don't
micro-optimize readable code without a measured reason.

### 7. Fail loudly at contract boundaries

Invalid combinations are rejected with descriptive `assert`s, for example "n_classes and
context_embedder cannot both be specified", rather than silently coerced.

-> Validate argument combinations in constructors and at the top of `forward`, and put the fix in
the message.

### 8. Research velocity, single maintainer

Features grow on `feature/*` branches and are merged once they train. The README To-Do list is
the roadmap. Experiments (`local/`, `notebooks/`, `outputs/`) are disposable and untracked.

-> Keep changes focused and reviewable. One feature or one fix per change, no drive-by refactors.

### 9. Code carries its tests

Research code fails silently: a sign error in a schedule or a swapped CFG branch still trains, and
the damage only shows up as worse samples weeks later. Unit tests are where the paper's invariants
become executable: an oracle denoiser gives zero loss, Euler is exact on a constant field, RoPE
depends only on relative position. A test is part of the change, not a follow-up.

-> Every change under `src/` ships with tests (`testing.md`). Prefer tests that pin a
mathematical invariant over tests that only check shapes. When a test exposes a known bug, keep
asserting the correct behavior and mark it as a strict xfail.

## Accepted trade-offs (don't "fix" these unasked)

| Trade-off | Why it is accepted |
|---|---|
| Some duplication between `MMDiT`, `DDT` and `SprintDiT` (patchify, context projection, init) | Each architecture reads standalone next to its paper. Blocks are shared (`sprint.py` and `ddt.py` import them from `mmdit.py`), and the SPRINT merge unified widths to `inner_dim`; further consolidation is a deliberate choice, not a cleanup |
| Mutable default arguments (`extra_args: dict = {}`) in many signatures | They are never mutated in place. A mass refactor would churn every file for no behavior change |
| `compute_loss` / `denoise` write `model_inputs["x"]` in place | Avoids copying large batches. It is documented in the docstrings, and callers must not reuse the dict (see `reference/gotchas.md`) |
| Validation is val loss plus image grids, with no in-loop FID | Keeps the loop cheap. Metrics are a known open item |
| Variants are constructor flags (`simple_dit`, `prediction_type`, `logits_normal`) | Same math, small delta. A new class is reserved for a different algorithm |

## When in doubt

- **Variant or new thing?** If the core math is the same and the change is small, add a
  constructor flag. If it is a different algorithm, write a new class and register it.
- **Where does the code go?** On the axis that owns the concept (`architecture.md`). If two axes
  seem to own it, the contract between them is probably missing a key.
- **Clever or plain?** Plain, unless a profiler says otherwise.
- **Follow the paper or "improve" it?** Follow the paper and cite it. Put deviations behind a flag
  and document them.
- **Unsure about the maintainer's intent?** Check `reference/workstreams.md` and `git log` for the
  area, then ask.

Last verified: 2026-12-13 against `main` @ 68cd78e.
