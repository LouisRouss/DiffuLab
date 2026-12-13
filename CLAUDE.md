# DiffuLab: agent guide

DiffuLab is a PyTorch library for training diffusion and flow-matching image models from scratch.
A training run is composed of interchangeable parts: a **denoiser** (the network), a **diffusion
formulation** with its **sampler**, and a **trainer**. Optional parts are conditioning embedders,
"vision towers" (VAEs) for latent diffusion, and auxiliary losses such as REPA. It is a research
codebase with one maintainer. Mathematical correctness and readable code come before features.

This file is always in context. The rest of the knowledge base lives in `.claude/knowledge/` and is read
**on demand**. Open a file only when the routing below sends you there.

## Non-negotiables

Full list and rationale: `.claude/knowledge/constraints.md`.

1. **Code ships with unit tests.** Every new or changed behavior under `src/` gets tests in the
   same change, and a bug fix starts with a failing regression test. The verify loop (below)
   passes before you report work as done. How to test: `.claude/knowledge/testing.md`.
2. **Strict typing stays at zero errors.** `basedpyright` runs in strict mode and is clean today.
   Type every signature and annotate tensors with jaxtyping shapes. Use `# type: ignore` only at
   third-party boundaries.
3. **Contracts are load-bearing.** The TypedDicts (`ModelInput`, `ModelOutput`, `StepResult`,
   `SamplingOutput`, `BatchData`, `ContextEmbedderOutput`) and the ABCs (`Denoiser`, `Diffusion`,
   `Sampler`, `LossFunction`, `VisionTower`, `ContextEmbedder`, `REPA`, `RewardModel`) are shared
   by every component. Changing one is a cross-cutting change: update every implementer and the
   owning knowledge doc, and propose the plan before editing.
4. **The library is config-agnostic.** Code in `src/diffulab/` never reads Hydra/OmegaConf
   objects, environment-specific paths or CLI args. Wiring happens only in `examples/`.
5. **No heavyweight side effects without asking.** That covers launching training
   (`accelerate launch`, `python examples/...`), downloading pretrained weights (Hugging Face Hub,
   `torch.hub`), logging to wandb, and running precompute jobs over datasets.
6. **Hands off personal scratch.** `local/`, `notebooks/`, `outputs/` and `data/` are git-ignored
   working areas: don't edit them, and don't treat them as the source of truth. Never commit
   absolute machine paths, dataset locations or credentials (the repo is public).
7. **Stay in scope.** The code has known sharp edges (`.claude/knowledge/reference/gotchas.md`).
   If you find one that is unrelated to your task, report it rather than fixing it.
8. **New runtime dependencies need approval.** Feature-specific dependencies go in an optional
   extra (`repa`, `prefgrpo`, ...) in `pyproject.toml`.

## Verify loop

```bash
uv run ruff format .                  # CI runs: ruff format --check
uv run ruff check .                   # isort rules, line length 120
uv run basedpyright                   # strict; must stay at 0 errors
uv run typos                          # spell check over the whole repo, also in CI
uv run python -c "import diffulab"    # import smoke test
uv run pytest                         # unit tests: CPU-only, no downloads
```

`pytest` is not set up on `main` yet. The first agent that writes tests performs the one-time
bootstrap in `.claude/knowledge/testing.md`. Throwaway scripts are fine for exploring, but they
don't replace tests. Never launch a training run as verification.

## Knowledge tiers

| Tier | Files | Read when |
|------|-------|-----------|
| **T0 Always on** | `CLAUDE.md` | Always loaded |
| **T1 Foundations** | `.claude/knowledge/constraints.md` | Before your first code edit in a session |
|  | `.claude/knowledge/testing.md` | Before writing or changing code (every change ships with tests), and for any test or CI work |
|  | `.claude/knowledge/architecture.md` | You add a class, touch a contract, or cross a package boundary |
|  | `.claude/knowledge/philosophy.md` | You face a design choice: new abstraction, refactor, API shape, "flag or new class?" |
| **T2 Subsystems** | `.claude/knowledge/subsystems/{diffusion,networks,training,data,configs}.md` | You will touch the files that doc owns |
| **T3 Reference** | `.claude/knowledge/reference/gotchas.md` | Debugging, or editing a file it lists |
|  | `.claude/knowledge/reference/glossary.md` | You meet an unfamiliar term, acronym or paper |
|  | `.claude/knowledge/reference/workstreams.md` | Planning a feature, working on a branch, or asked about status |
| **T4 Ground truth** | The code and docstrings, the papers cited in them, `git log` | Always. Code beats docs: if they disagree, trust the code and fix the doc |

**Reading protocol, by task size**

- *Question about the code*: T0, then read the code. Add the owning T2 doc if you need the "why".
- *Local fix* (one function): `constraints.md` + `testing.md` (start with a failing regression
  test), then the relevant section of the owning T2 doc.
- *New component* (sampler, denoiser, loss, embedder, dataset, ...): `constraints.md` +
  `testing.md` § What to test + `architecture.md` + the owning T2 doc's **recipe** section.
- *Writing tests for existing code*: `testing.md` (bootstrap + backfill order), then the owning T2
  doc for the semantics you are pinning down.
- *Cross-cutting change* (contract, ABC, trainer loop, registry): all of T1 + every affected T2
  doc. Write a plan and get agreement before editing.

Stop reading once you have what you need. Do not load all of `.claude/knowledge/` up front.

## Routing table

Paths in the "Read" column, and every path between knowledge docs, are relative to
`.claude/knowledge/`. Paths in the "Start from" column are relative to `src/diffulab/` unless they
start with a top-level folder.

| The task involves... | Read | Start from |
|---|---|---|
| A formulation (EDM, reflow, eps/x0/v parametrization), timestep sampling, schedules, shift, CFG | `subsystems/diffusion.md` | `diffuse/modelizations/flow.py` |
| A sampler (Heun, DPM-Solver, ...) | `subsystems/diffusion.md` § Samplers | `diffuse/samplers/flow/euler.py` |
| A denoiser, block, attention, RoPE | `subsystems/networks.md` § Denoisers | `networks/denoisers/mmdit.py`, `ddt.py`, `sprint.py` |
| Text or image conditioning | `subsystems/networks.md` § Embedders | `networks/embedders/qwen.py` |
| Latent diffusion, VAE, latent scale/bias | `subsystems/networks.md` § Vision towers + `subsystems/data.md` | `networks/vision_towers/flux2.py` |
| REPA, DINO features, any auxiliary loss | `subsystems/training.md` § Losses + `subsystems/networks.md` § REPA | `training/losses/repa.py` |
| Training loop, EMA, compile, mixed precision, checkpoints, resume, wandb | `subsystems/training.md` | `training/trainers/base_trainer.py` |
| GRPO / RL alignment, reward models | `subsystems/training.md` § GRPO + `subsystems/diffusion.md` | `training/trainers/grpo_trainer.py` |
| Datasets, MDS shards, precomputed latents/features, aspect-ratio buckets | `subsystems/data.md` | `datasets/imagenet.py` |
| Configs, Hydra overrides, launching or wiring a run | `subsystems/configs.md` | `configs/`, `examples/train_diffusion.py` |
| A bug: NaN, shape mismatch, "trains fine but samples are bad" | `reference/gotchas.md` first, then the owning T2 doc | |
| Writing or fixing tests, test layout, fakes, CI | `testing.md` | `tests/`, branch `test/unit_tests`, `.github/workflows/` |
| Backfilling tests for existing code | `testing.md` § Backfilling + the owning T2 doc | `diffuse/` first |
| "Is X done / planned / in progress?" | `reference/workstreams.md` | `README.md` To-Do |

## Fast lookups

- Public API: `src/diffulab/__init__.py`.
- String-to-class registries: `Diffuser.model_registry`, `Flow.sampler_registry`,
  `GaussianDiffusion.sampler_registry`, `RepaLoss.encoder_registry`. Find them with
  `grep -rn "_registry" src`.
- Tensor contracts: `networks/denoisers/common.py`, `diffuse/samplers/common.py`,
  `diffuse/utils.py`, `datasets/base.py`, `networks/embedders/common.py`.
- Building blocks (RoPE, RMSNorm/QKNorm, modulation, label embedding, SwiGLU):
  `networks/utils/nn.py`.
- The paper behind a module: its header comment or the "References" section of its class
  docstring. Index: `.claude/knowledge/reference/glossary.md`.
- Dependency pins: `pyproject.toml`. `diffusers` and `transformers` are pinned exactly, on purpose.
- Git workflow, branch prefixes, commit style: `CONTRIBUTING.md`.

## Keeping the knowledge base true

- If you change a contract, registry key, config key or convention, update the owning doc in the
  same change.
- If you fix a gotcha, delete its entry from `reference/gotchas.md` and remove its strict-xfail
  marker from the tests in the same change.
- Each knowledge doc ends with a `Last verified:` line. Update it when you re-check that doc
  against the code.
- Docs record intent, invariants and contracts. They do not paraphrase argument lists; the code
  already holds those.
- Never `@`-import knowledge files into this file. That would load them every session and defeat
  the tiers.
