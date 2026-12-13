# Workstreams and roadmap

> Tier 3. Read when you plan a feature, start work on a branch, or answer "is X done / planned /
> in progress?". This is a **snapshot** and goes stale. Refresh it with `git branch -a`,
> `git log --oneline main..<branch>`, `git diff --stat main <branch>` and the README To-Do list.

## Branches (snapshot 2026-12-13)

| Branch | State | What it holds |
|---|---|---|
| `main` | Stable base (last commit 2026-01-10, `68cd78e`, "Feature/sprint (#11)") | What every file in `.claude/knowledge/` describes |
| `feature/SPRINT` | Merged into `main` as PR #11 | `SprintDiT` (`denoisers/sprint.py`), `MMDiTSingleStreamBlock`, the unified `inner_dim` width across DiT-family denoisers, batched N-D RoPE, `PrecomputedEmbedder` and `SmolVLMTextEmbedder`, REPA hook rework, sprint configs. Uncommitted follow-up work (a SPRINT example script, further losses) may exist locally: ask before assuming it does not |
| `feature/RAE` | Paused (last commit 2025-11-22), not merged | RAE vision tower (`vision_towers/rae.py`), `RAETrainer` with a GAN / hinge option (`training/trainers/extra/`), RAE loss, axial RoPE |
| `feature/PrefGRPO` | Merged into `main` as PR #9 (squash); a 3-line diff remains | GRPO trainer, reward model, Qwen embedder, FLUX.2 VAE, aspect-ratio buckets |
| `test/unit_tests` | Paused (last commit 2025-08-26), behind `main`. **Harvest it, don't merge it.** Its seed fixture and fixed CI workflow were harvested on `fix/trainer-accumulation-ema`; the MMDiT and UNet suites remain (see `testing.md` § Bootstrap) | pytest suites for MMDiT and UNet (`tests/unit_tests/networks/denoisers/`), a `unit_tests.yml` CI workflow, small fixes to `mmdit.py` / `unet.py`. Its `pyproject.toml` / `uv.lock` are stale, and its mocks predate `ContextEmbedderOutput` |

On a feature branch, the branch's code wins over these docs. Note the differences you find, and
offer to update `.claude/knowledge/` when the branch is merged.

## Roadmap (open README To-Do items)

- Unit tests: since 2026-12-13 this is a **standing rule** (every change ships with tests), plus a
  **backfill** of the existing code that is about to start. Follow `testing.md`: bootstrap,
  harvesting `test/unit_tests`, backfill order, and CI wiring.
- DDPM loss parametrizations (eps / x0 / v) and learned variance. See `subsystems/diffusion.md`.
- Reflow.
- EDM. See the "Add a formulation" recipe in `subsystems/diffusion.md`.
- Toy-dataset trainings for more tasks (conditional generation, image-to-image via `x_context`).
- LoRA / DoRA fine-tuning.
- SPRINT text-to-image run wiring: the config exists but no dataset or example script on `main`
  feeds `PrecomputedEmbedder` yet (see `gotchas.md` G14).
- Longer term (README "Concept" section): adapters, and feature injection for specialized
  inference.

## Before starting a roadmap item

1. Check whether a branch already covers it: `git branch -a` and
   `git log --all --oneline -- <path>`.
2. Read the owning T2 doc's recipe.
3. Agree on scope with the user. Roadmap items are research choices, not chores.

Last verified: 2026-12-13.
