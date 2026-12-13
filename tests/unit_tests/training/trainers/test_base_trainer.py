from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pytest
import torch
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from diffulab.datasets.base import BatchData
from diffulab.diffuse import Diffuser
from diffulab.networks.denoisers.common import ModelInput
from diffulab.networks.denoisers.mmdit import MMDiT
from diffulab.training import BaseTrainer, RepaLoss
from diffulab.training.utils import AverageMeter
from tests.fakes import InMemoryDataset

if TYPE_CHECKING:
    from tests.unit_tests.training.trainers.conftest import TrainerFactory

INNER_DIM = 32
N_TOKENS = 16  # 8x8 inputs cut into 2x2 patches
DINO_DIM = 8


class LinearDiffuser:
    """Stands in for `Diffuser` with a deterministic loss, so the expected gradients are known exactly."""

    def __init__(self) -> None:
        self.denoiser = nn.Linear(3, 1, bias=False)
        self.extra_losses: list[nn.Module] = []

    def draw_timesteps(self, batch_size: int) -> Tensor:
        return torch.zeros(batch_size)

    def compute_loss(
        self, model_inputs: ModelInput, timesteps: Tensor, extra_args: dict[str, Any]
    ) -> dict[str, Tensor]:
        return {"loss": self.denoiser(model_inputs["x"]).pow(2).mean()}

    def gradient(self, x: Tensor) -> Tensor:
        weight = self.denoiser.weight.detach().clone().requires_grad_(True)
        (x @ weight.T).pow(2).mean().backward()  # type: ignore[reportUnknownMemberType]
        return cast(Tensor, weight.grad)


def tiny_mmdit() -> MMDiT:
    return MMDiT(
        simple_dit=True, input_channels=3, inner_dim=INNER_DIM, embedding_dim=32, num_heads=2, patch_size=2, depth=2
    )


def image_batches(n_batches: int, batch_size: int = 2) -> DataLoader[BatchData]:
    """Batches of 8x8 images with precomputed REPA targets, as `ImageNetLatentREPA` provides them."""
    items: list[BatchData] = [
        {"model_inputs": {"x": torch.randn(3, 8, 8)}, "extra": {"dst_features": torch.randn(N_TOKENS, DINO_DIM)}}
        for _ in range(n_batches * batch_size)
    ]
    return DataLoader(InMemoryDataset(items), batch_size=batch_size)


def parameter_distance(a: dict[str, Tensor], b: dict[str, Tensor]) -> float:
    return sum(((a[k] - b[k]) ** 2).sum().item() for k in a if a[k].is_floating_point()) ** 0.5


class TestBaseTrainerTrainingStep:
    @pytest.mark.parametrize("accumulation", [1, 3])
    def test_each_optimizer_step_uses_the_mean_gradient_of_its_micro_batches(
        self, make_trainer: "TrainerFactory", accumulation: int
    ) -> None:
        trainer = make_trainer(BaseTrainer, n_epoch=1, gradient_accumulation_step=accumulation)
        diffuser = LinearDiffuser()
        weight = diffuser.denoiser.weight
        # lr=0 keeps the weights fixed, so every micro-batch gradient can be computed on its own.
        raw_optimizer = torch.optim.SGD(diffuser.denoiser.parameters(), lr=0.0)
        stepped_grads: list[Tensor] = []

        def record_gradient(optimizer: Optimizer, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            stepped_grads.append(cast(Tensor, weight.grad).clone())

        raw_optimizer.register_step_pre_hook(record_gradient)
        diffuser.denoiser, optimizer = cast(
            tuple[nn.Linear, Optimizer],
            trainer.accelerator.prepare(diffuser.denoiser, raw_optimizer),  # type: ignore[reportUnknownMemberType]
        )
        micro_batches = [torch.randn(2, 3) for _ in range(2 * accumulation)]

        for x in micro_batches:
            with trainer.accelerator.accumulate(diffuser.denoiser):  # type: ignore[reportUnknownMemberType]
                trainer.training_step(
                    diffuser=cast(Diffuser, diffuser),
                    optimizer=optimizer,
                    batch={"model_inputs": {"x": x}},
                    tracker=AverageMeter(),
                )

        expected = [
            torch.stack([diffuser.gradient(x) for x in micro_batches[start : start + accumulation]]).mean(dim=0)
            for start in range(0, len(micro_batches), accumulation)
        ]
        assert len(stepped_grads) == len(expected)
        for stepped, mean_gradient in zip(stepped_grads, expected):
            torch.testing.assert_close(stepped, mean_gradient)


class TestBaseTrainerTrain:
    @pytest.mark.parametrize("multi_gpu", [False, True], ids=["single_process", "multi_gpu_wrapping"])
    def test_trains_with_repa_and_ema(
        self, make_trainer: "TrainerFactory", logged_images: list[Any], multi_gpu: bool
    ) -> None:
        denoiser = tiny_mmdit()
        repa = RepaLoss(
            load_dino=False,
            alignment_layer=1,
            denoiser_dimension=INNER_DIM,
            hidden_dim=16,
            embedding_dim=DINO_DIM,
            coeff=0.5,
        )
        diffuser = Diffuser(
            denoiser, sampling_method="euler", model_type="rectified_flow", n_steps=4, extra_losses=[repa]
        )
        optimizer = torch.optim.Adam([*denoiser.parameters(), *repa.proj.parameters()], lr=1e-3)
        initial_denoiser = {k: v.clone() for k, v in denoiser.state_dict().items()}
        initial_proj = {k: v.clone() for k, v in repa.proj.state_dict().items()}
        trainer = make_trainer(
            BaseTrainer, multi_gpu=multi_gpu, n_epoch=2, gradient_accumulation_step=2, use_ema=True, ema_update_every=1
        )

        trainer.train(diffuser, optimizer, image_batches(4), val_dataloader=image_batches(1), val_steps=2)

        assert {"denoiser.pt", "optimizer.pt", "ema.pt", "RepaLoss.pt"} <= {p.name for p in trainer.save_path.iterdir()}
        assert parameter_distance(denoiser.state_dict(), initial_denoiser) > 0
        assert parameter_distance(repa.proj.state_dict(), initial_proj) > 0
        assert len(logged_images) == 2  # one validation grid per epoch
        # Validation swapped the EMA model in and out: REPA must observe the training denoiser again.
        dst_features = torch.randn(2, N_TOKENS, DINO_DIM)
        with torch.no_grad():
            denoiser(torch.randn(2, 3, 8, 8), torch.rand(2))
            first = repa(dst_features=dst_features)
            denoiser(torch.randn(2, 3, 8, 8), torch.rand(2))
            second = repa(dst_features=dst_features)
        assert not torch.allclose(first, second)

    def test_resuming_keeps_the_checkpointed_ema(self, make_trainer: "TrainerFactory", tmp_path: Path) -> None:
        denoiser = tiny_mmdit()
        checkpointed_ema = tiny_mmdit().state_dict()  # another initialization: the EMA of the interrupted run
        ema_ckpt = tmp_path / "ema_to_resume.pt"
        torch.save(checkpointed_ema, ema_ckpt)
        diffuser = Diffuser(denoiser, sampling_method="euler", model_type="rectified_flow", n_steps=4)
        trainer = make_trainer(BaseTrainer, n_epoch=51, use_ema=True, ema_update_every=1)

        trainer.train(
            diffuser,
            torch.optim.Adam(denoiser.parameters(), lr=1e-3),
            image_batches(2),
            val_dataloader=image_batches(1),
            log_validation_images=False,
            ema_ckpt=str(ema_ckpt),
            epoch_start=50,
        )

        saved_ema: dict[str, Tensor] = torch.load(trainer.save_path / "ema.pt")
        # 50 epochs in, the EMA decay is past its warm-up: two more updates barely move the resumed EMA,
        # whereas an EMA re-initialized from the online model would sit next to it.
        assert parameter_distance(saved_ema, checkpointed_ema) < 0.25 * parameter_distance(
            saved_ema, denoiser.state_dict()
        )
