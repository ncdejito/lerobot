#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for gradient_checkpointing support in DiffusionPolicy."""

import pytest
import torch

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE


def _make_config(**kwargs) -> DiffusionConfig:
    return DiffusionConfig(
        input_features={
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(6,)),
            OBS_ENV_STATE: PolicyFeature(type=FeatureType.ENV, shape=(4,)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(6,))},
        n_obs_steps=2,
        horizon=8,
        n_action_steps=4,
        down_dims=(32, 64),
        diffusion_step_embed_dim=32,
        num_train_timesteps=10,
        **kwargs,
    )


def _make_batch(batch_size: int = 2) -> dict:
    return {
        OBS_STATE: torch.randn(batch_size, 2, 6),
        OBS_ENV_STATE: torch.randn(batch_size, 2, 4),
        ACTION: torch.randn(batch_size, 8, 6),
        "action_is_pad": torch.zeros(batch_size, 8, dtype=torch.bool),
    }


@pytest.mark.timeout(60)
def test_gradient_checkpointing_forward_and_backward():
    """gradient_checkpointing=True must not break training forward+backward."""
    policy = DiffusionPolicy(_make_config(gradient_checkpointing=True)).train()
    loss, _ = policy.forward(_make_batch())
    assert loss.requires_grad
    loss.backward()
    assert torch.isfinite(loss)


@pytest.mark.timeout(60)
def test_gradient_checkpointing_flag_set_on_unet():
    """Verify the flag is actually set on the unet, not silently ignored."""
    policy = DiffusionPolicy(_make_config(gradient_checkpointing=True))
    assert policy.diffusion.unet.gradient_checkpointing is True


@pytest.mark.timeout(60)
def test_gradient_checkpointing_off_by_default():
    policy = DiffusionPolicy(_make_config())
    assert policy.diffusion.unet.gradient_checkpointing is False


@pytest.mark.timeout(60)
def test_gradient_checkpointing_output_matches_baseline():
    """Outputs with and without checkpointing must be numerically identical."""
    torch.manual_seed(0)
    baseline = DiffusionPolicy(_make_config(gradient_checkpointing=False)).train()
    torch.manual_seed(0)
    ckpt = DiffusionPolicy(_make_config(gradient_checkpointing=True)).train()

    batch = _make_batch()
    torch.manual_seed(42)
    loss_base, _ = baseline.forward(batch)
    torch.manual_seed(42)
    loss_ckpt, _ = ckpt.forward(batch)

    torch.testing.assert_close(loss_base, loss_ckpt)


@pytest.mark.timeout(60)
def test_gradient_checkpointing_disabled_during_eval():
    """checkpoint.checkpoint is a no-op at eval time; model must still run."""
    policy = DiffusionPolicy(_make_config(gradient_checkpointing=True)).eval()
    policy.reset()
    obs = {
        OBS_STATE: torch.randn(1, 6),
        OBS_ENV_STATE: torch.randn(1, 4),
    }
    with torch.no_grad():
        action = policy.select_action(obs)
    assert action.shape[-1] == 6
