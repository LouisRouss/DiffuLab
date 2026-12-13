"""GRPOTrainer tests.

Batches hold a single prompt: `Flow.compute_loss_grpo` cannot handle several yet (gotchas G15).
"""

from typing import TYPE_CHECKING, Any, cast

import pytest
import torch
from ema_pytorch import EMA  # type: ignore[reportMissingTypeStubs]
from torch import Tensor
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from diffulab.datasets.base import BatchData, BatchDataGRPO
from diffulab.diffuse import Diffuser
from diffulab.diffuse.utils import SamplingOutput
from diffulab.networks.denoisers.common import ModelInput
from diffulab.networks.denoisers.mmdit import MMDiT
from diffulab.training import GRPOTrainer
from diffulab.training.utils import AverageMeter
from tests.fakes import FakeContextEmbedder, FakeRewardModel, InMemoryDataset, PromptDenoiser

if TYPE_CHECKING:
    from tests.unit_tests.training.trainers.conftest import TrainerFactory

RESOLUTION = (8, 8)


def prompt_diffuser() -> Diffuser:
    return Diffuser(PromptDenoiser(), sampling_method="euler_maruyama", model_type="rectified_flow", n_steps=3)


def prompt_batch(captions: list[str]) -> BatchDataGRPO:
    return {"model_inputs": {"context": torch.randn(len(captions), 4, 8)}, "extra": {"captions": captions}}


def prompt_batches(captions: list[str]) -> DataLoader[dict[str, Any]]:
    """One prompt per batch: its precomputed text embeddings, and its caption collated into a list."""
    items: list[dict[str, Any]] = [
        {"model_inputs": {"context": torch.randn(4, 8)}, "extra": {"captions": caption}} for caption in captions
    ]
    return DataLoader(InMemoryDataset(items), batch_size=1)


class TestGRPOTrainerSampling:
    @pytest.mark.parametrize("n_image_per_prompt", [1, 2])
    def test_samples_are_not_inference_tensors(self, make_trainer: "TrainerFactory", n_image_per_prompt: int) -> None:
        trainer = make_trainer(GRPOTrainer, n_epoch=1)

        _, samples = trainer.sample_model(prompt_diffuser(), prompt_batch(["a cat"]), n_image_per_prompt, RESOLUTION)

        # Sampling runs under inference mode, and autograd cannot save inference tensors for the GRPO loss.
        assert not any(cast(Tensor, value).is_inference() for value in samples.values())

    @pytest.mark.xfail(
        strict=True,
        raises=TypeError,
        reason="gotchas G16: the GRPO `context` key reaches MMDiT.forward, which takes `initial_context`",
    )
    def test_sampling_drives_a_text_conditioned_mmdit(self, make_trainer: "TrainerFactory") -> None:
        denoiser = MMDiT(
            input_channels=3,
            inner_dim=48,
            embedding_dim=32,
            num_heads=2,
            patch_size=2,
            depth=1,
            classifier_free=True,
            context_embedder=FakeContextEmbedder(8, 16),
        )
        diffuser = Diffuser(denoiser, sampling_method="euler_maruyama", model_type="rectified_flow", n_steps=2)
        trainer = make_trainer(GRPOTrainer, n_epoch=1)

        _, samples = trainer.sample_model(diffuser, prompt_batch(["a cat"]), 2, RESOLUTION)

        assert samples["x"].shape == (2, 3, *RESOLUTION)


class TestGRPOTrainerTrainingStep:
    def test_takes_one_optimizer_step_on_the_mean_gradient_of_its_images(
        self, make_trainer: "TrainerFactory", monkeypatch: pytest.MonkeyPatch
    ) -> None:
        n_image_per_prompt = 3
        trainer = make_trainer(GRPOTrainer, n_epoch=1, timestep_fraction=1.0)
        diffuser = prompt_diffuser()
        params = [p for p in diffuser.denoiser.parameters() if p.requires_grad]
        reward_model = FakeRewardModel(n_image_per_prompt)
        batch = prompt_batch(["a cat"])
        repeated_batch, samples = trainer.sample_model(diffuser, batch, n_image_per_prompt, RESOLUTION)

        def replay_samples(*args: Any, **kwargs: Any) -> tuple[BatchData, SamplingOutput]:
            return repeated_batch, samples

        monkeypatch.setattr(trainer, "sample_model", replay_samples)
        assert "extra" in repeated_batch
        advantages = reward_model(images=samples["x"], context=repeated_batch["extra"]["captions"]).clone()
        per_image_grads: list[tuple[Tensor, ...]] = []
        for i in range(n_image_per_prompt):
            loss = diffuser.compute_loss(
                model_inputs=cast(
                    ModelInput, {k: cast(Tensor, v)[i : i + 1] for k, v in repeated_batch["model_inputs"].items()}
                ),
                grpo=True,
                grpo_args={
                    "sampling": cast(SamplingOutput, {k: cast(Tensor, v)[i : i + 1] for k, v in samples.items()}),
                    "advantages": advantages[i : i + 1],
                    "eps": trainer.eps,
                    "timestep_fraction": 1.0,
                    "guidance_scale": 0,
                },
            )["loss"]
            per_image_grads.append(torch.autograd.grad(loss, params))
        expected = [torch.stack(grads).mean(dim=0) for grads in zip(*per_image_grads)]

        # lr=0 keeps the weights fixed while the step runs.
        raw_optimizer = torch.optim.SGD(params, lr=0.0)
        stepped_grads: list[list[Tensor]] = []

        def record_gradients(optimizer: Optimizer, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            stepped_grads.append([cast(Tensor, p.grad).clone() for p in params])

        raw_optimizer.register_step_pre_hook(record_gradients)
        optimizer = cast(Optimizer, trainer.accelerator.prepare(raw_optimizer))  # type: ignore[reportUnknownMemberType]
        scheduler = torch.optim.lr_scheduler.StepLR(raw_optimizer, step_size=1)
        ema = EMA(diffuser.denoiser, update_every=1)

        with trainer.accelerator.accumulate(diffuser.denoiser):  # type: ignore[reportUnknownMemberType]
            trainer.training_step(
                diffuser,
                optimizer,
                batch,
                AverageMeter(),
                reward_model,
                n_image_per_prompt,
                RESOLUTION,
                scheduler=scheduler,
                per_batch_scheduler=True,
                ema_denoiser=ema,
            )

        assert len(stepped_grads) == 1
        for stepped, mean_gradient in zip(stepped_grads[0], expected):
            torch.testing.assert_close(stepped, mean_gradient)
        assert scheduler.last_epoch == 1
        assert ema.step.item() == 1  # type: ignore[reportUnknownMemberType]


class TestGRPOTrainerValidation:
    def test_validation_step_scores_each_image_with_its_caption(self, make_trainer: "TrainerFactory") -> None:
        trainer = make_trainer(GRPOTrainer, n_epoch=1)
        reward_model = FakeRewardModel(n_image_per_prompt=2)

        trainer.validation_step(
            prompt_diffuser(), prompt_batch(["a cat"]), AverageMeter(), reward_model, 2, RESOLUTION, guidance_scale=0
        )

        assert reward_model.received_contexts == [["a cat", "a cat"]]

    def test_log_images_samples_one_image_per_prompt(
        self, make_trainer: "TrainerFactory", logged_images: list[Any]
    ) -> None:
        trainer = make_trainer(GRPOTrainer, n_epoch=1)

        trainer.log_images(
            prompt_diffuser(), [prompt_batch(["a cat", "a dog"])], epoch=0, val_steps=2, image_resolution=RESOLUTION
        )

        assert [tuple(image.shape) for image in logged_images] == [(3, *RESOLUTION)] * 2


class TestGRPOTrainerTrain:
    @pytest.mark.parametrize("multi_gpu", [False, True], ids=["single_process", "multi_gpu_wrapping"])
    def test_trains_with_ema_and_validation(
        self, make_trainer: "TrainerFactory", logged_images: list[Any], multi_gpu: bool
    ) -> None:
        diffuser = prompt_diffuser()
        denoiser = cast(PromptDenoiser, diffuser.denoiser)
        initial_conv = denoiser.conv.weight.detach().clone()
        trainer = make_trainer(
            GRPOTrainer, multi_gpu=multi_gpu, n_epoch=1, use_ema=True, ema_update_every=1, timestep_fraction=1.0
        )

        trainer.train(
            diffuser,
            FakeRewardModel(),
            torch.optim.Adam(denoiser.parameters(), lr=1e-2),
            prompt_batches(["a cat", "a dog"]),
            val_dataloader=prompt_batches(["a bird"]),
            n_image_per_prompt=2,
            image_resolution=RESOLUTION,
            val_steps=2,
        )

        assert {"denoiser.pt", "optimizer.pt", "ema.pt"} <= {p.name for p in trainer.save_path.iterdir()}
        assert not torch.equal(denoiser.conv.weight, initial_conv)
        assert not any(p.requires_grad for p in denoiser.context_embedder.parameters())
        assert len(logged_images) == 1
