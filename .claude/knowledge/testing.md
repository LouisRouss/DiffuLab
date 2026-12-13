# Testing

> Tier 1. **Read before writing or changing any code under `src/`**: every such change ships
> with unit tests. Also read it when you backfill tests for existing code, or when you touch
> `tests/` or the test CI. The rule itself is in `constraints.md` § 1; this doc explains how to
> follow it.

## The rule

- **Code carries its tests.** Any new or changed behavior under `src/diffulab/` lands with unit
  tests in the same change. A change without tests is incomplete, not "done with a follow-up".
- **Bug fixes start with a failing test.** Write the regression test, watch it fail, then fix.
- **Refactors keep the suite green without editing assertions.** If an assertion has to change,
  the behavior changed, so say so.
- **Tests are code.** They pass `ruff` and **basedpyright strict** (`tests/` is in its
  `include`), so fixtures and test functions are fully typed.
- Throwaway scripts in your scratch space are fine for exploring, but they never replace tests.

## Current state and remaining bootstrap

pytest is set up. It is in the `dev` extra, `[tool.pytest.ini_options]` in `pyproject.toml`
configures it, and CI runs it on pull requests that are not drafts and on pushes to `main`
(`.github/workflows/unit_tests.yml`). The project has no build backend, so `uv sync` does not
install `diffulab`: `pythonpath = ["src"]` makes pytest import it from the source tree.

What exists:

- `tests/conftest.py`: the autouse fixture that seeds torch and Python's `random` (the GRPO loss
  draws its timesteps with `random`).
- `tests/fakes.py`: `InMemoryDataset`, `FakeContextEmbedder`, `PromptDenoiser` (a tiny denoiser
  that takes GRPO's `context`) and `FakeRewardModel`.
- `tests/unit_tests/training/trainers/conftest.py`: `make_trainer` builds a trainer on CPU with
  `Accelerator`, `HOME_PATH` and `WANDB_DIR` patched and no tracker; `logged_images` records what
  reaches `wandb.Image`. `make_trainer(..., multi_gpu=True)` wraps every prepared module that has
  trainable parameters in DistributedDataParallel over a one-process gloo group, which catches
  attribute access through the wrappers a multi-GPU run creates.
- Suites for both trainers, `Flow.compute_loss_grpo`, `PrefGRPORewardModel` (patched backbone) and
  the Qwen embedder.

One bootstrap step remains: harvest the MMDiT and UNet suites from branch `test/unit_tests`
(`tests/unit_tests/networks/denoisers/`). **Do not merge that branch.**

- Adapt them to the current contracts. Their `MockContextEmbedder` returns a tuple, but
  `ContextEmbedder.forward` now returns a `ContextEmbedderOutput`, and the SPRINT merge renamed
  the widths to `inner_dim`.
- Add type annotations. The fixtures there are untyped and fail strict basedpyright.
- **Ignore that branch's `pyproject.toml` and `uv.lock`.** They are stale: they drop the exact
  `diffusers` / `transformers` pins, the `prefgrpo` extra and basedpyright.
- When done, delete this step, update the `test/unit_tests` row in `reference/workstreams.md`, and
  bump `Last verified`.

## Layout and conventions

- `tests/unit_tests/` mirrors `src/diffulab/`: `src/diffulab/diffuse/modelizations/flow.py` is
  tested in `tests/unit_tests/diffuse/modelizations/test_flow.py`.
- Every test directory has an `__init__.py`. This avoids module-name collisions between
  same-named test files and lets tests import shared helpers as `from tests.fakes import ...`.
- Shared **test doubles** live in `tests/fakes.py`. These are tiny implementations of the ABCs:
  a fake `ContextEmbedder` and `RewardModel` exist; add a `VisionTower`, a `REPA` encoder or a
  scripted "oracle" denoiser that returns a known target when a test first needs one. Shared
  fixtures go in the nearest `conftest.py`.
- Write one `Test<ClassName>` class per class under test, as on `test/unit_tests`, with small
  dimensions as class-scoped fixtures. Test names state the expectation:
  `test_add_noise_at_t1_returns_noise`.
- Determinism: the root `conftest.py` seeds torch and `random` for every test. Compare floats with
  `torch.testing.assert_close`, never `==`.

## What a unit test here must not do

- **No network, no downloads.** Never instantiate the real Qwen3-VL, FLUX.2 VAE, DC-AE,
  DINOv2/v3, SD3 encoders or reward VLM. Use a fake that satisfies the ABC. To test a wrapper
  class's own logic, `unittest.mock.patch` its `from_pretrained` or `torch.hub.load` call.
- **CPU only, small and fast.** Use tiny dimensions: a few channels, 2-4 heads, depth 1-2, 8x8
  inputs. Aim for well under a second per test. Mark anything longer `slow`. Mark anything
  that needs CUDA `gpu` and also add
  `@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")`.
- **No side effects outside `tmp_path`.** No wandb, and no writes to `~/experiments`,
  `~/.cache/diffulab` or `outputs/`.
- **No `Trainer` construction without patching.** `Trainer.__init__` asserts that the accelerate
  config exists, creates directories under `~` and initializes wandb. Build trainers with the
  `make_trainer` fixture (`tests/unit_tests/training/trainers/conftest.py`), which patches all
  three. A trainer change gets a test with `multi_gpu=True` as well: attribute access through
  Accelerate's wrappers only fails there.

## Known bugs: strict xfail

When a correct test fails because of an entry in `reference/gotchas.md`, do not fix the bug in a
test-writing pass. Keep the test asserting the **correct** behavior, and mark it:

```python
@pytest.mark.xfail(strict=True, reason="gotchas G3: MMDiT intermediate_features is always empty")
```

With `strict=True`, the eventual fix makes the suite fail. That forces whoever fixes the bug to
remove the marker and the gotcha entry together. If you find a bug that is not in
`reference/gotchas.md`, add it there with its evidence, add the xfail test, and report it.

## What to test, by component

| Component | Minimum checks |
|---|---|
| **Denoiser** | Output shape, including `output_channels` and the `x_context` channel concat. Per-sample independence: perturbing sample 0 leaves sample 1's output unchanged. `p=0` and `p=1` outputs differ when `classifier_free`, and `p > 0` raises when not. Invalid constructor combinations raise. A backward pass gives every trainable parameter a gradient. `use_checkpoint=True` matches `False`. Two resolutions work in separate calls |
| **SprintDiT** (in addition to Denoiser) | In `train()` the deep layers see exactly `max(1, int(S * (1 - drop_rate)))` tokens, and `restore_tokens` puts kept tokens back at their original positions (mask token elsewhere). In `eval()` nothing is dropped and the output is deterministic. `p=1` replaces the deep path with mask tokens. Seed or use `eval()` before comparing outputs |
| **Formulation** (`Diffusion`) | `add_noise` at the endpoints (flow: `t=0` gives the data, `t=1` the noise). `draw_timesteps` shape, dtype, range and shift formula. `set_steps` grid length, endpoints and monotonicity (and `timestep_map` when respacing). An **oracle denoiser** (returns the true target for a fixed `noise`) gives about zero loss. The loss dict has `"loss"` plus each extra loss's `name`. CFG combines the two branches as `u + s * (c - u)`; check it with a fake denoiser that returns different constants for `p=0` and `p=1`. `denoise(return_intermediates=True)` returns the documented `SamplingOutput` keys and shapes |
| **Sampler** | Exact on an analytic case: Euler with constant `v` gives `x_prev = x_t - v * (t_curr - t_prev)`. `StepResult` has the documented keys. Euler-Maruyama is deterministic when `x_prev` is given, and its `logprob` equals `torch.distributions.Normal(mean, std).log_prob(x_prev)` |
| **nn building blocks** | RoPE preserves norms and makes `q . k` depend only on relative position. `LabelEmbed` with `p=1` maps every label to the null class. `timestep_embedding` has the right shape. `space_timesteps` returns the requested number of distinct steps |
| **Auxiliary loss** | Use a tiny denoiser that exposes `.layers`. Calling `set_model` twice attaches exactly one hook. `forward` raises before any model forward has run. The value is finite, differentiable and within its bounds (REPA: `[0, 2 * coeff]`). Re-pointing to a copied model (the EMA swap) works |
| **Wrapper of a pretrained model** (embedder, vision tower, REPA encoder, reward model) | Patch the backbone. `drop_conditions` keeps everything at `p=0` and drops everything at `p=1`. Reshapes are exact inverses (e.g. the Flux2 pixel-unshuffle in `encode` vs `decode`). Input-range validation raises |
| **Dataset** | Item keys, dtypes and value range (`[-1, 1]` for pixels). `collate_fn` stacks tensors and keeps `initial_context` a `list[str]`. `MultiARBatchSampler` batches are single-bucket, and `len()` matches iteration. For MDS-backed datasets, write a 4-sample shard to `tmp_path` with `MDSWriter` and read it back |
| **Configs** | Every `configs/train_*.yaml` composes with Hydra's compose API, and every `_target_` imports. Don't instantiate pretrained models |

## Backfilling tests for existing code

Work in this order: highest value per effort first, with no downloads needed early on.

1. `diffuse/`: `Flow`, `GaussianDiffusion`, the four samplers, `space_timesteps`, `Diffuser`.
   This is pure math, the easiest to pin down with oracles.
2. The `networks/utils/nn.py` building blocks.
3. Denoisers: harvest and adapt the MMDiT and UNet suites from `test/unit_tests` (the SPRINT merge
   renamed widths to `inner_dim`, so their constructors need updating), then add DDT and SprintDiT.
4. `training/losses/repa.py` with a fake encoder (`load_dino=False`, `dst_features` given).
5. Datasets: the in-memory ones, `collate_fn`, `MultiARBatchSampler`, tiny MDS shards.
6. Pretrained-model wrappers, with patched backbones.
7. Config composition.
8. Trainers: extend the existing suites, built with `make_trainer`.

Expect to hit `reference/gotchas.md` entries along the way (G3, G6, G8 and G9 at least). Use
strict xfail as above, and report new bugs instead of fixing them.

## Running

```bash
uv run pytest                                   # full suite
uv run pytest tests/unit_tests/diffuse -q       # one subsystem
uv run pytest -k "flow and add_noise" -x        # by name, stop at the first failure
uv run pytest -m "not slow"                     # quick loop
```

Last verified: 2026-12-13 against `fix/trainer-accumulation-ema` (base `main` @ b533096).
