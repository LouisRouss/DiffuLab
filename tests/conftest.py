"""Fixtures shared by the whole test suite."""

import random
from collections.abc import Iterator

import pytest
import torch


@pytest.fixture(autouse=True)
def seed_random_generators() -> Iterator[None]:
    """Seed torch and Python's `random` (used by the GRPO loss) so every test is reproducible."""
    torch.manual_seed(42)  # type: ignore[reportUnknownMemberType]
    random.seed(42)
    yield
