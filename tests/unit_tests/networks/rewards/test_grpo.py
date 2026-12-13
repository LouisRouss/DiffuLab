from unittest.mock import patch

import pytest
import torch

pytest.importorskip("qwen_vl_utils", reason="needs the prefgrpo extra")

from diffulab.networks.rewards.grpo import PrefGRPORewardModel


class TestPrefGRPORewardModel:
    @pytest.mark.xfail(
        strict=True,
        raises=AssertionError,
        reason="gotchas G17: forward asserts one caption per prompt, its helpers one caption per image",
    )
    def test_forward_accepts_one_caption_per_image(self) -> None:
        with (
            patch("diffulab.networks.rewards.grpo.Qwen2_5_VLForConditionalGeneration"),
            patch("diffulab.networks.rewards.grpo.AutoProcessor"),
        ):
            reward_model = PrefGRPORewardModel(version="3b", n_image_per_prompt=2)
        # Equal win rates for both images of the prompt, instead of asking the VLM judge.
        with patch.object(PrefGRPORewardModel, "compute_pairwise_advantages", return_value=torch.zeros(1, 2)):
            advantages = reward_model(images=torch.rand(2, 3, 8, 8), context=["a cat", "a cat"])

        assert advantages.shape == (2,)
