from typing import cast

import pytest
import torch
from torch import Tensor

from diffulab.diffuse import Diffuser
from diffulab.diffuse.utils import SamplingOutput
from diffulab.networks.denoisers.common import ModelInput
from tests.fakes import PromptDenoiser


class TestFlowComputeLossGRPO:
    @pytest.mark.xfail(
        strict=True,
        raises=RuntimeError,
        reason="gotchas G15: (batch,) advantages broadcast against per-element log-probabilities",
    )
    def test_loss_over_several_prompts_is_a_finite_scalar(self) -> None:
        diffuser = Diffuser(PromptDenoiser(), sampling_method="euler_maruyama", model_type="rectified_flow", n_steps=2)
        context = torch.randn(2, 4, 8)
        sampling = diffuser.generate(
            model_inputs=cast(ModelInput, {"context": context}),
            data_shape=(2, 3, 8, 8),
            use_tqdm=False,
            return_intermediates=True,
        )
        # Leave inference mode, so that only the loss computation is under test.
        sampling = cast(SamplingOutput, {k: cast(Tensor, v).clone() for k, v in sampling.items()})

        loss = diffuser.compute_loss(
            model_inputs=cast(ModelInput, {"context": context}),
            grpo=True,
            grpo_args={"sampling": sampling, "advantages": torch.tensor([1.0, -1.0]), "guidance_scale": 0},
        )["loss"]

        assert loss.dim() == 0 and torch.isfinite(loss)
