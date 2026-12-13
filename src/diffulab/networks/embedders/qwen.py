import random
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor
from transformers import Qwen2Tokenizer, Qwen3VLForConditionalGeneration

from diffulab.networks.embedders.common import ContextEmbedder, ContextEmbedderOutput

if TYPE_CHECKING:
    from transformers import Qwen3VLTextConfig


class QwenTextEmbedder(ContextEmbedder):
    def __init__(
        self, model_id: str = "Qwen/Qwen3-VL-2B-Instruct", device: str | torch.device = "cuda", max_length: int = 1024
    ) -> None:
        super().__init__()
        self.model: Qwen3VLForConditionalGeneration = Qwen3VLForConditionalGeneration.from_pretrained(  # type: ignore
            model_id, device_map=device, dtype="auto"
        )
        self.model.eval()
        self.model.requires_grad_(False)
        self.tokenizer: Qwen2Tokenizer = Qwen2Tokenizer.from_pretrained(model_id, device_map=device)  # type: ignore
        self.prompt_template: str = self._get_prompt_template()
        self.prompt_template_encoder_start_idx = 34
        self.max_length = max_length

        # transformers 5 types `text_config` as `dict | PreTrainedConfig | None`; it is always built by then.
        text_config = cast("Qwen3VLTextConfig", self.model.config.text_config)
        self._output_size: tuple[int] = (text_config.hidden_size,)
        self._n_output = 1

    def _get_prompt_template(self) -> str:
        return (
            "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, "
            "spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )

    def drop_conditions(self, context: list[str], p: float) -> list[str]:
        """Randomly drop prompts for classifier-free guidance style training.

        Args:
            context (list[str]): Original list of prompt strings.
            p (float): Drop probability.

        Returns:
            list[str]: context with some entries replaced by empty strings.
        """
        return ["" if random.random() < p else c for c in context]

    def forward(self, context: list[str], p: float = 0, force_padding: bool = False) -> ContextEmbedderOutput:
        """Compute Qwen text embeddings.

        Args:
            context (list[str]): List of input prompt strings.
            p (float): Probability of dropping the condition (replacing with empty string).

        Returns:
            ContextEmbedderOutput:
                Sequence embeddings of shape ``[B, N_ctx, D]`` where ``N_ctx`` is the number of tokens after prompt template
                and ``D`` is the model hidden size.
                Attention mask of shape ``[B, N_ctx]`` indicating non-padding tokens.

        """
        context_dropped = self.drop_conditions(context, p)
        prompt_texts = [self.prompt_template.format(c) for c in context_dropped]
        tokens = self.tokenizer(
            prompt_texts,
            max_length=self.max_length + self.prompt_template_encoder_start_idx,
            padding=True if not force_padding else "max_length",
            truncation=True,
            return_tensors="pt",
        ).to(self.model.device)

        # The embeddings are the last decoder layer's output *before* the final RMSNorm: what
        # `hidden_states[-1]` returned for Qwen3-VL under transformers 4, and what trained checkpoints expect.
        # transformers 5 applies the norm to `hidden_states[-1]`, so read the norm's input instead.
        pre_norm: list[Tensor] = []
        handle = self.model.model.language_model.norm.register_forward_hook(
            lambda _module, args, _output: pre_norm.append(cast(Tensor, args[0]))
        )
        try:
            self.model(
                input_ids=tokens.input_ids,  # type: ignore
                attention_mask=tokens.attention_mask,  # type: ignore
            )
        finally:
            handle.remove()
        embeddings = pre_norm[-1]

        embeddings = embeddings[:, self.prompt_template_encoder_start_idx :, :]
        attn_mask = tokens.attention_mask[:, self.prompt_template_encoder_start_idx :]  # type: ignore

        return ContextEmbedderOutput(
            embeddings=embeddings,
            attn_mask=attn_mask,  # type: ignore
        )
