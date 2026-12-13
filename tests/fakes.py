"""Tiny implementations of DiffuLab's ABCs, for tests that must not download pretrained models."""

from typing import TypeVar

import torch
from jaxtyping import Float
from torch import Tensor, nn
from torch.utils.data import Dataset

from diffulab.networks.denoisers.common import Denoiser, ModelOutput
from diffulab.networks.embedders.common import ContextEmbedder, ContextEmbedderOutput
from diffulab.networks.rewards.common import RewardModel

ItemT = TypeVar("ItemT")


class InMemoryDataset(Dataset[ItemT]):
    """A map-style dataset over ready-made items, collated by the default `collate_fn`."""

    def __init__(self, items: list[ItemT]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> ItemT:
        return self.items[index]


class FakeContextEmbedder(ContextEmbedder):
    """Projects precomputed text embeddings. `p` blanks each sample's condition with probability `p`."""

    def __init__(self, input_dim: int = 8, output_dim: int = 8) -> None:
        super().__init__()
        self._n_output = 1
        self._output_size = (output_dim,)
        self.proj = nn.Linear(input_dim, output_dim)

    def drop_conditions(self, context: Tensor, p: float) -> Tensor:
        keep = (torch.rand(context.shape[0], device=context.device) >= p).to(context.dtype)
        return context * keep.view(-1, *([1] * (context.dim() - 1)))

    def forward(self, context: Float[Tensor, "batch seq_len dim"], p: float = 0) -> ContextEmbedderOutput:
        return {"embeddings": self.proj(self.drop_conditions(context, p))}


class PromptDenoiser(Denoiser):
    """Tiny text-conditioned denoiser that takes the GRPO inputs (`ModelInputGRPO`): `context` holds
    precomputed text embeddings.

    Every parameter takes part in every forward pass, as DistributedDataParallel requires.
    """

    def __init__(self, channels: int = 3, context_dim: int = 8) -> None:
        super().__init__()
        self.classifier_free = True
        self.context_embedder = FakeContextEmbedder(context_dim, channels)
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.time_proj = nn.Linear(1, channels)

    def forward(
        self,
        x: Float[Tensor, "batch channels height width"],
        timesteps: Float[Tensor, "batch"],
        context: Float[Tensor, "batch seq_len dim"],
        p: float = 0.0,
    ) -> ModelOutput:
        condition = self.context_embedder(context, p)["embeddings"].mean(dim=1)
        bias = condition + self.time_proj(timesteps[:, None].to(x.dtype))
        return {"x": self.conv(x) + bias[:, :, None, None]}


class FakeRewardModel(RewardModel):
    """Rewards image brightness and standardizes the rewards within each prompt's group of images.

    Like the `RewardModel` ABC, it scores under inference mode. It enforces the documented contract
    (one caption per image) and records the captions it receives.
    """

    def __init__(self, n_image_per_prompt: int = 2) -> None:
        super().__init__(n_image_per_prompt)
        self.received_contexts: list[list[str]] = []

    @torch.inference_mode()
    def forward(
        self, images: Float[Tensor, "batch n_channels height width"], context: list[str]
    ) -> Float[Tensor, "batch"]:
        assert len(context) == images.shape[0], f"expected one caption per image, got {len(context)} for {len(images)}"
        self.received_contexts.append(list(context))
        rewards = images.mean(dim=(1, 2, 3)).view(-1, self.n_image_per_prompt)
        std = rewards.std(dim=1, keepdim=True, correction=0).clamp_min(1e-6)
        return ((rewards - rewards.mean(dim=1, keepdim=True)) / std).flatten()
