"""Trainers that run in-process on CPU: no accelerate config, no wandb, no writes outside `tmp_path`.

Set `multi_gpu=True` to reproduce what changes on a multi-GPU run: `Accelerator.prepare` returns every module
that has trainable parameters wrapped in DistributedDataParallel, which hides the module's own attributes.
"""

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Protocol, TypeVar

import pytest
import torch.distributed as dist
from accelerate import Accelerator  # type: ignore[reportMissingTypeStubs]
from accelerate.state import AcceleratorState, GradientState  # type: ignore[reportMissingTypeStubs]
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from diffulab.training.trainers import common
from diffulab.training.trainers.common import Trainer

TrainerT = TypeVar("TrainerT", bound=Trainer)


class TrainerFactory(Protocol):
    def __call__(self, trainer_cls: type[TrainerT], *, multi_gpu: bool = False, **kwargs: Any) -> TrainerT: ...


def _cpu_accelerator_without_trackers(**kwargs: Any) -> Accelerator:
    kwargs.update(log_with=None, cpu=True)
    return Accelerator(**kwargs)


@pytest.fixture
def logged_images(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Data passed to `wandb.Image` during the test, instead of wandb media files."""
    images: list[Any] = []

    def record(data: Any, caption: str | None = None) -> Any:
        images.append(data)
        return data

    monkeypatch.setattr(common.wandb, "Image", record)
    return images


@pytest.fixture
def gloo_process_group(tmp_path: Path) -> Iterator[None]:
    """A one-process gloo group: enough to build DistributedDataParallel wrappers on CPU."""
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'gloo_init'}", rank=0, world_size=1)
    yield
    if dist.is_initialized():  # `Accelerator.end_training` destroys it at the end of `train`
        dist.destroy_process_group()


def _prepare_like_multi_gpu(accelerator: Accelerator, monkeypatch: pytest.MonkeyPatch) -> None:
    prepare: Callable[..., Any] = accelerator.prepare  # type: ignore[reportUnknownMemberType]
    prepare_model = accelerator.prepare_model

    def wrap(obj: Any) -> Any:
        if isinstance(obj, nn.Module) and any(p.requires_grad for p in obj.parameters()):
            return DistributedDataParallel(obj)
        return obj

    def wrapped_prepare(*args: Any, **kwargs: Any) -> Any:
        prepared = prepare(*args, **kwargs)
        return wrap(prepared) if len(args) == 1 else tuple(wrap(obj) for obj in prepared)

    def wrapped_prepare_model(model: nn.Module, *args: Any, **kwargs: Any) -> Any:
        return wrap(prepare_model(model, *args, **kwargs))

    monkeypatch.setattr(accelerator, "prepare", wrapped_prepare)
    monkeypatch.setattr(accelerator, "prepare_model", wrapped_prepare_model)


@pytest.fixture
def make_trainer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, logged_images: list[Any]
) -> Iterator[TrainerFactory]:
    home = tmp_path / "home"
    accelerate_config = home / ".cache" / "huggingface" / "accelerate" / "default_config.yaml"
    accelerate_config.parent.mkdir(parents=True)
    accelerate_config.touch()
    monkeypatch.setattr(common, "HOME_PATH", home)
    monkeypatch.setattr(common, "Accelerator", _cpu_accelerator_without_trackers)
    monkeypatch.delenv("WANDB_DIR", raising=False)  # Trainer.__init__ sets it; this restores it afterwards

    def make(trainer_cls: type[TrainerT], *, multi_gpu: bool = False, **kwargs: Any) -> TrainerT:
        trainer = trainer_cls(save_path=tmp_path / "experiments", **kwargs)
        if multi_gpu:
            request.getfixturevalue("gloo_process_group")
            _prepare_like_multi_gpu(trainer.accelerator, monkeypatch)
        return trainer

    yield make
    # Accelerate keeps its state in process-wide singletons.
    AcceleratorState._reset_state(reset_partial_state=True)  # type: ignore[reportPrivateUsage]
    GradientState._reset_state()  # type: ignore[reportPrivateUsage]
