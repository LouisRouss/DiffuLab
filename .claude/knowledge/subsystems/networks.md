# Subsystem: networks (`src/diffulab/networks/`)

> Tier 2. Read when you touch denoisers, transformer blocks, positional embeddings, conditioning
> embedders, vision towers (VAEs), REPA encoders or reward models. `networks/` is the leaf layer:
> it must not import from `diffuse/`, `training/` or `datasets/`.

## Denoisers (`denoisers/`)

| Class | File | Notes |
|---|---|---|
| `Denoiser` (ABC) | `common.py` | `nn.Module` with `classifier_free: bool` and `forward(x, timesteps, ...) -> ModelOutput`. The same file defines `ModelInput`, `ModelOutput` and the GRPO input types |
| `UNetModel` | `unet.py` | UNet with ResBlocks, scale-shift norm and attention / transformer blocks, adapted from OpenAI guided-diffusion. Used for MNIST |
| `MMDiT` | `mmdit.py` | `simple_dit=True`: class-conditional DiT (`DiTBlock`). `simple_dit=False`: SD3-style MMDiT with joint text + image attention (`MMDiTBlock`), which needs a `context_embedder` |
| `DDT` | `ddt.py` | Decoupled encoder / decoder transformer (arXiv 2504.05741). The encoder is DiT or MMDiT blocks in `self.layers`; the decoder is DiT blocks conditioned on the encoder output |
| `SprintDiT` | `sprint.py` | SPRINT (arXiv 2510.21986). Encoder (`self.layers`, the name REPA hooks) -> **deep layers on a random subset of image tokens** (`drop_rate`, training only) -> `restore_tokens` fills dropped positions with a learned `mask_token` -> decoder. The `p` passed to `forward` is both the CFG drop probability and the **path-drop** probability: with `p=1` the deep path is replaced by mask tokens ("path-free guidance"). In `eval()` no tokens are dropped |

Common transformer anatomy (MMDiT, DDT):

- **One width:** blocks run at a single `inner_dim`. Text tokens are projected to `inner_dim` by
  `context_embed`, and there is no separate `input_dim` / `hidden_dim` / `context_dim` (configs use
  `inner_dim`). `n_single_stream_blocks` replaces the last MMDiT blocks with
  `MMDiTSingleStreamBlock`s, which process text and image tokens as one sequence.
- `patchify` is a strided `Conv2d` followed by `rearrange`. It stores `grid_size` on `self`, which
  `unpatchify` and RoPE read back, so one forward call handles one resolution.
- Time: sinusoidal `timestep_embedding` -> MLP. Labels: `LabelEmbed`, with a null class when
  `classifier_free`. Pooled text (embedders with `n_output == 2`): `mlp_pooled_context` is added to
  the time embedding.
- Positions: **N-D RoPE** (`RotaryPositionalEmbeddingNDim`, `get_cos_sin_ndim_grid`), batched:
  position ids are `[B, S, n_axes]` and cos / sin are `[B, S, dim/2]`, so SPRINT can gather per-sample
  subsets of tokens. The axes
  are (H, W) for DiT and (L, H, W) for MMDiT, where text tokens get `(i, 0, 0)` and image tokens
  `(0, h, w)`. `rope_axes_dim` must sum to `head_dim * partial_rotary_factor`; by default it is
  split evenly.
- Blocks: adaLN modulation (`Modulation` -> `ModulationOut`), `QKNorm`, SDPA attention, optional
  gradient checkpointing. Final layer: `ModulatedLastLayer` with zero-initialized adaLN.
- `forward` keyword arguments mirror `ModelInput`: `initial_context`, `p`, `y`, `x_context`
  (concatenated on channels, which is the image-to-image hook) and `intermediate_features`.
  `initial_context` and `y` are mutually exclusive.

## Embedders (`embedders/`)

- `ContextEmbedder` ABC: properties `n_output` (1 = token embeddings; 2 = pooled + tokens) and
  `output_size` (a tuple with one dim per output); methods `drop_conditions(context, p)` and
  `forward(context, p) -> ContextEmbedderOutput`.
- **The embedder applies dropout itself.** The denoiser passes `p` through, and the embedder
  replaces dropped prompts with `""`.
- `QwenTextEmbedder`: the Qwen3-VL last decoder layer's output **before** the final RMSNorm,
  computed after a fixed system-prompt template (the template's token prefix is cut at
  `prompt_template_encoder_start_idx`). It returns `attn_mask`. That pre-norm tensor is what
  transformers 4 returned as `hidden_states[-1]` and what trained checkpoints expect; transformers 5
  normalizes `hidden_states[-1]`, so the embedder reads the final norm's input through a hook.
  Unlike SmolVLM, its `forward` is not wrapped in `@torch._dynamo.disable`.
- `SD3TextEmbedder`: CLIP-L + CLIP-G (pooled) + T5, with `n_output = 2`.
- `SmolVLMTextEmbedder`: same pattern as Qwen with SmolVLM-256M (lighter); its `forward` is
  wrapped in `@torch._dynamo.disable`.
- `PrecomputedEmbedder`: no backbone. `initial_context` is an already-computed
  `ContextEmbedderOutput` (`embeddings` + `attn_mask`), and dropout swaps in a **null embedding**
  loaded from `path_null_embedding`. Pairs with the offline text-embedding stage in `data.md`.
- Embedders are frozen. `BaseTrainer` also freezes `denoiser.context_embedder` unless
  `train_embedder=True`.

## Vision towers (`vision_towers/`)

- `VisionTower` ABC: `encode`, `decode`, `forward`, `compression_factor`, `latent_channels`, plus
  `latent_scale` / `latent_bias`, each a float or a broadcastable Tensor.
- `DCAE`: DC-AE from diffusers, with `latent_scale = config.scaling_factor`.
- `Flux2VAE`: the FLUX.2 VAE. Latents are **2x2 pixel-unshuffled** (channels x4, spatial /2).
  Scale and bias are per-channel, taken from the VAE's BatchNorm running statistics. `encode`
  accepts input in [0, 1] or [0, 255] and raises on anything else. `decode` returns [-1, 1].
- `compute_on_dataset(...)` reads an MDS dataset and writes a copy with an added
  `vision_latents` column. This is how latents get precomputed (see `data.md`).

## REPA encoders (`repa/`)

- The `REPA` ABC provides `encoder`, `embedding_dim`, `preprocess` and
  `forward(x) -> [B, seq, dim]`, plus `compute_on_dataset` to precompute `dst_features`.
- `DinoV2` (torch.hub; registered in `RepaLoss.encoder_registry`) resamples its positional
  embedding so that its token grid matches the denoiser's (`target_seq_len` or resolution).
  `DinoV3` exists but is neither registered nor exported.
- `PerceiverResampler` (adapted from lucidrains' flamingo-pytorch): maps projected denoiser
  tokens to a fixed number of latents when the token counts differ.
- The loss side of REPA is in `training.md` § Losses.

## Rewards (`rewards/`)

The `RewardModel` ABC has `forward(images, context) -> [B]` and `n_image_per_prompt`.
`PrefGRPORewardModel` uses a VLM judge for pairwise preferences and turns the win rates into
advantages (Pref-GRPO). It needs the `prefgrpo` extra.

## Building blocks (`utils/`)

`nn.py`: `timestep_embedding`, `LabelEmbed`, `RotaryPositionalEmbedding(NDim)`,
`get_cos_sin_ndim_grid`, `RMSNorm`, `QKNorm`, `PackedSwiGLU`, `Modulation` / `ModulationOut` /
`modulate`, and the UNet helpers (`normalization`, `Upsample`, `Downsample`). `utils.py`:
`exists`, `default`, `zero_module`. **Reuse these.** Don't re-implement a near-copy inside a new
denoiser file.

## Recipes

### Add a denoiser (e.g. a new transformer variant)

1. Check `reference/workstreams.md` first, in case a branch already covers it.
2. Create `denoisers/<name>.py` with a `Denoiser` subclass and set `self.classifier_free`.
   Signature: `forward(x, timesteps, initial_context=None, p=0.0, y=None, x_context=None,
   intermediate_features=False) -> ModelOutput`. The output `"x"` keeps the input's spatial
   shape, with `output_channels` channels.
3. Build it from `utils/nn.py` and the existing `DiTBlock` / `MMDiTBlock` /
   `MMDiTSingleStreamBlock` where possible (as `SprintDiT` does), at a single `inner_dim`. If it
   should support REPA, name the hookable block stack `self.layers`.
4. Initialize like `MMDiT._init_weights`: Xavier for Linear and Conv, zero for adaLN.
5. Export it from `denoisers/__init__.py`, `networks/__init__.py` and `src/diffulab/__init__.py`,
   then add `configs/model/<name>.yaml`.
6. Test (`tests/unit_tests/networks/denoisers/test_<name>.py`, see `testing.md`
   § What to test → Denoiser) on CPU with tiny dimensions: output shape, per-sample independence,
   `p=1` vs `p=0` with `classifier_free=True`, a backward pass that reaches every parameter you
   expect to train, checkpointing equivalence, and two resolutions in separate calls. Use the
   fakes in `tests/fakes.py` for the context embedder.

### Add a context embedder

Subclass `ContextEmbedder`. Set `_n_output` and `_output_size`, implement `drop_conditions` and
`forward`, and freeze the backbone in the constructor. Return `attn_mask` if sequences are
padded. Add `configs/embedder/<name>.yaml`. The example script injects it with
`instantiate(cfg.model, context_embedder=embedder)`. Test the wrapper with its backbone patched
(`testing.md` § What to test → Wrapper of a pretrained model), and add a matching fake to
`tests/fakes.py` so denoiser tests can use it without downloads.

### Add a vision tower

Subclass `VisionTower` and pass `latent_scale` / `latent_bias` to `super().__init__`. `decode`
must return pixels in [-1, 1]. Document the input range `encode` expects. Add
`configs/vision_tower/<name>.yaml`. Any change to scale or bias invalidates previously
precomputed latents and trained checkpoints. Test it with the autoencoder patched: reshapes are
exact inverses, input-range validation raises, and `decode` output stays in [-1, 1].

## Pitfalls specific to this subsystem

See `reference/gotchas.md`: `MMDiT(intermediate_features=True)` returns no features,
`UNetModel` names its text kwarg `context` instead of `initial_context`, and nothing on `main`
feeds `PrecomputedEmbedder` yet (G14).

Last verified: 2026-12-13 against `main` @ 68cd78e.
