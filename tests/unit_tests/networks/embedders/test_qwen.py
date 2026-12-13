from unittest.mock import patch

import torch
from torch import Tensor
from transformers import BatchEncoding, Qwen3VLConfig, Qwen3VLForConditionalGeneration

from diffulab.networks.embedders.qwen import QwenTextEmbedder

VOCAB_SIZE = 256
HIDDEN_SIZE = 32


class CharTokenizer:
    """Character-level stand-in for `Qwen2Tokenizer`: right padding, truncation, no download."""

    def __call__(
        self, texts: list[str], max_length: int, padding: bool | str, truncation: bool, return_tensors: str
    ) -> BatchEncoding:
        ids = [[ord(c) % VOCAB_SIZE for c in t][:max_length] for t in texts]
        length = max_length if padding == "max_length" else max(len(i) for i in ids)
        input_ids = torch.zeros(len(ids), length, dtype=torch.long)
        attention_mask = torch.zeros(len(ids), length, dtype=torch.long)
        for row, seq in enumerate(ids):
            input_ids[row, : len(seq)] = torch.tensor(seq)
            attention_mask[row, : len(seq)] = 1
        return BatchEncoding({"input_ids": input_ids, "attention_mask": attention_mask})


def tiny_qwen3_vl() -> Qwen3VLForConditionalGeneration:
    config = Qwen3VLConfig(
        text_config={
            "vocab_size": VOCAB_SIZE,
            "hidden_size": HIDDEN_SIZE,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 1, 1]},
        },
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "num_heads": 4,
            "intermediate_size": 64,
            "out_hidden_size": HIDDEN_SIZE,
            "deepstack_visual_indexes": [0],
        },
    )
    return Qwen3VLForConditionalGeneration(config).eval()


def make_embedder(max_length: int = 64) -> QwenTextEmbedder:
    torch.manual_seed(0)  # type: ignore[reportUnknownMemberType]
    model = tiny_qwen3_vl()
    with (
        patch.object(Qwen3VLForConditionalGeneration, "from_pretrained", return_value=model),
        patch("diffulab.networks.embedders.qwen.Qwen2Tokenizer.from_pretrained", return_value=CharTokenizer()),
    ):
        return QwenTextEmbedder(model_id="tiny", device="cpu", max_length=max_length)


class TestQwenTextEmbedder:
    prompts = ["a red cat", "two dogs running on a sunny beach next to a lighthouse"]

    def test_embeddings_are_last_decoder_layer_output_before_final_norm(self) -> None:
        # transformers 4 returned the pre-norm residual stream as `hidden_states[-1]` for Qwen3-VL, transformers 5
        # returns it after the final RMSNorm. Checkpoints were trained on the pre-norm features, so keep them.
        embedder = make_embedder()
        language_model = embedder.model.model.language_model
        captured: list[Tensor] = []
        handle = language_model.layers[-1].register_forward_hook(
            lambda _module, _args, output: captured.append(output[0] if isinstance(output, tuple) else output)  # type: ignore[reportUnknownArgumentType]
        )
        try:
            out = embedder(self.prompts)
        finally:
            handle.remove()

        start = embedder.prompt_template_encoder_start_idx
        expected = captured[-1][:, start:, :]
        torch.testing.assert_close(out["embeddings"], expected)
        post_norm = language_model.norm(captured[-1])[:, start:, :]
        assert not torch.allclose(out["embeddings"], post_norm), "embeddings must not go through the final RMSNorm"

    def test_output_shape_and_mask_drop_the_prompt_template(self) -> None:
        max_length = 256  # longer than every prompt, so nothing is truncated
        embedder = make_embedder(max_length=max_length)
        out = embedder(self.prompts, force_padding=True)
        start = embedder.prompt_template_encoder_start_idx
        assert out["embeddings"].shape == (len(self.prompts), max_length, HIDDEN_SIZE)
        assert out["attn_mask"].shape == (len(self.prompts), max_length)
        n_valid = [len(embedder.prompt_template.format(p)) - start for p in self.prompts]
        assert out["attn_mask"].sum(dim=-1).tolist() == n_valid
        assert embedder.output_size == (HIDDEN_SIZE,)

    def test_forward_leaves_no_hook_on_the_model(self) -> None:
        embedder = make_embedder()
        embedder(self.prompts)  # transformers installs its own output-recording hooks on the first call
        modules = list(embedder.model.modules())
        before = [len(m._forward_hooks) for m in modules]  # type: ignore[reportPrivateUsage]
        embedder(self.prompts)
        assert [len(m._forward_hooks) for m in modules] == before  # type: ignore[reportPrivateUsage]
