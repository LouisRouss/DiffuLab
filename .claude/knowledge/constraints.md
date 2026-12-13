# Constraints

> Tier 1. **Read this before your first code edit in a session.** It lists the rules a change
> must respect. **MUST** means CI enforces it or something breaks without it. **SHOULD** is house
> style that reviewers expect. The reasons behind them are in `philosophy.md`. The contracts
> referred to here are listed in `architecture.md`.

## 1. Verification (MUST)

A change is done only when all of these pass locally:

| Check | Command | Enforced by |
|---|---|---|
| Format | `uv run ruff format .` (CI runs `--check`) | CI `lint_and_typecheck` |
| Lint (isort rules, `combine-as-imports`) | `uv run ruff check .` | CI |
| Types: basedpyright **strict** over `src/diffulab`, `tests/`, `examples/` | `uv run basedpyright` | CI |
| Spelling, markdown included | `uv run typos` (+ `uv run typos .claude` after editing knowledge docs) | CI `spelling.yml` |
| Import smoke | `uv run python -c "import diffulab"` | you |
| **Unit tests** | `uv run pytest` | you; CI `unit_tests.yml` (pull requests that are not drafts, pushes to `main`) |
| All of the above + pyupgrade, EOF/whitespace, yaml/toml, large files, `uv-lock`, gitleaks | `uv run pre-commit run --all-files` | pre-commit hooks |

- **Code carries its unit tests.** Every new or changed behavior under `src/diffulab/` ships with
  tests in the same change. A bug fix starts with a regression test that fails before the fix. A
  refactor keeps the existing assertions unchanged. Layout, test doubles, the per-component
  checklist and the bootstrap are in `testing.md`.
- Never claim "tested" for something you only type-checked or ran in a throwaway script.
- The CI lint job runs only when `src/**` or `tests/**` change. `examples/` is still
  type-checked, so run basedpyright yourself after editing it.
- `typos` skips hidden folders, so `.claude/` is not checked by a plain run or by the CI
  spell-check. Check it explicitly.

## 2. Python and typing (MUST)

- **Interpreter:** 3.13 (`.python-version`). `pyproject.toml` says `>=3.10`, but the code already
  uses `typing.NotRequired`, so 3.11 is the real floor. Don't use PEP 695 syntax (`type X = ...`,
  `def f[T]()`) or anything else newer than 3.11.
- **basedpyright strict, 0 errors.** Annotate every parameter and return value. Prefer precise
  types over `Any`. Reserve `Any` for slots that are open by contract (`initial_context: Any`).
- **Tensor shapes use jaxtyping** at public boundaries: `Float[Tensor, "batch_size seq_len dim"]`,
  `Int[Tensor, "batch_size"]`. Ruff rule `F722` is disabled for this reason.
- **`# type: ignore` only at untyped third-party boundaries** (accelerate, ema_pytorch,
  diffusers, transformers, torchvision, timm, streaming), with the rule name where practical:
  `# type: ignore[reportUnknownMemberType]`. Use `typing.cast` to narrow a TypedDict after you
  mutate it.
- **Absolute imports** (`from diffulab.networks.denoisers.common import Denoiser`), sorted by
  ruff/isort, line length 120.

## 3. Contracts and layering (MUST)

- The shared TypedDicts and ABCs (`architecture.md` § Contracts and § Extension points) are the
  public seams.
  - **Extend** them with `NotRequired` keys. Never rename or remove a key, or change an
    abstract signature, without a plan that updates every implementer and the docs.
  - Every `Denoiser.forward` takes `x` and `timesteps` plus the `ModelInput` keys it supports, and
    returns a `ModelOutput` whose `"x"` has the input's spatial shape.
  - Every `Diffusion.compute_loss` returns a dict with key `"loss"`, plus one entry per extra
    loss keyed by `LossFunction.name`.
  - Every `Sampler.step` returns a `StepResult` with at least `x_prev` and `estimated_x0`.
- **Layering:** `networks/` imports nothing from `diffuse/`, `training/` or `datasets/`.
  Annotation-only imports that point up a layer go under `if TYPE_CHECKING:`.
- **Config-agnostic library:** nothing in `src/diffulab/` imports `hydra` or `omegaconf`, reads
  environment-specific paths, or parses CLI args. Wiring belongs in `examples/`.
- **Public API:** a new public class is exported from its subpackage `__init__.py` (and
  `__all__`). User-facing classes are also exported from `src/diffulab/__init__.py`.
- **Registries:** a new string-selectable variant (formulation, sampler, REPA encoder) is added
  to the right `*_registry` dict, and its key matches the class's `name` attribute where one
  exists.

## 4. Numerical conventions (MUST: checkpoints and configs depend on them)

- Pixel data is in **[-1, 1]**. Latents are fed to the denoiser as **`(z - latent_bias) *
  latent_scale`** and decoded with `z / latent_scale + latent_bias`.
- **Flow time:** `t` in `[0, 1]`, where **`t = 1` is pure noise** and `t = 0` is data.
  `x_t = (1 - t) * x0 + t * eps`, the velocity target is `eps - x0`, and the sampling timesteps
  run 1 -> 0.
- **Gaussian diffusion:** integer timesteps in `[0, steps - 1]`, an epsilon-prediction MSE
  objective, and respacing through `timestep_map`.
- **Classifier-free guidance:** the `p` key is the drop probability (`p=0` conditional, `p=1`
  unconditional). The formula is `pred_u + s * (pred_c - pred_u)`, and `s = 0` disables guidance.
- Changing any of these is a breaking change for trained checkpoints. Propose it; don't slip it in.

## 5. Pretrained and frozen models (MUST)

- Call `eval()` and `requires_grad_(False)` in the constructor, and never pass their parameters
  to the optimizer.
- Constructing one **downloads weights** (Hugging Face Hub or `torch.hub`): Qwen3-VL, the FLUX.2
  VAE, DC-AE, DINOv2/v3, the SD3 text encoders, reward VLMs. Don't instantiate them in checks or
  tests. Use tiny stand-ins that satisfy the ABC instead.
- Wrap modules that break `torch.compile` with `torch._dynamo.disable`, as
  `SmolVLMTextEmbedder.forward` does.

## 6. Side effects, data and safety (MUST)

- **Ask first** before you launch training, run `accelerate launch` or an `examples/` script,
  download weights, log to wandb, run a `compute_on_dataset` or `local/` precompute job, or do
  anything else that writes outside the repo or uses the GPU for more than a quick check.
- The trainer asserts that `~/.cache/huggingface/accelerate/default_config.yaml` exists, so
  `Trainer` cannot be constructed on a machine without `accelerate config`.
- **Do not edit** `local/`, `notebooks/`, `outputs/` or `data/`. They are git-ignored personal
  areas, so treat them as read-only context at best.
- **Never commit** absolute paths, usernames, dataset locations, API keys or wandb keys. The repo
  is public and gitleaks runs in pre-commit.
- **Dependencies:** don't hand-edit `uv.lock`. Add packages with `uv add` (or
  `uv add --optional <extra>`), and only after approval. `diffusers` and `transformers` are
  pinned exactly, so don't bump them casually.

## 7. Git (MUST, when you are asked to commit)

- Never commit directly to `main`. Branch with a prefix: `feature/`, `fix/`, `refactor/`,
  `docs/`, `test/` or `chore/`.
- Use conventional commit messages (`feat: ...`, `fix: ...`, `refactor: ...`) and PR titles.
- One concern per commit or PR. Don't mix a refactor with a behavior change.
- Details: `CONTRIBUTING.md`.

## 8. House style (SHOULD)

- **Docstrings:** Google style, on every public class and method: Args, Returns, and Notes or
  References when useful. Cite the paper with its arXiv link, and give the equation the code
  implements.
- **Asserts with actionable messages** for invalid argument combinations and contract violations.
- **Variants vs classes:** a constructor flag for a small variant of the same math, a new class
  plus a registry entry for a different algorithm.
- **Tensor reshapes** use `einops.rearrange` with named axes. Avoid long chains of `view` and
  `permute` in model code.
- **Attention** goes through `nn.functional.scaled_dot_product_attention` (flash kernels). Don't
  hand-roll softmax attention in new blocks.
- **Transformer blocks** support `use_checkpoint` through
  `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`. Initialization follows
  `MMDiT._init_weights`: Xavier for Linear and Conv, zero for `Modulation` and the final adaLN
  layer (adaLN-Zero).
- **Reuse `networks/utils/nn.py`** (RoPE, norms, modulation, label embedding). Don't copy a
  near-duplicate into a new file.
- **Logging:** both `logging` and `loguru` appear. Follow the file's existing choice. Trainer
  progress bars use `tqdm(..., disable=not accelerator.is_main_process)`.
- **Mutable default arguments** (`= {}`, `= []`) exist throughout. Never mutate a default in
  place. New code may use `None` defaults, but don't mass-convert existing signatures.
- **Comments** explain *why*, or give the paper equation. Don't narrate what the code does.

Last verified: 2026-12-13 against `main` @ 68cd78e.
