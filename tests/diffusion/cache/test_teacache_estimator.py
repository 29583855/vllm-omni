# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
import types
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

if "diffusers.models.transformers.transformer_glm_image" not in sys.modules:
    glm_image_module = types.ModuleType("diffusers.models.transformers.transformer_glm_image")

    class GlmImageCombinedTimestepSizeEmbeddings:
        def __init__(self, *args, **kwargs):
            del args, kwargs

    glm_image_module.GlmImageCombinedTimestepSizeEmbeddings = GlmImageCombinedTimestepSizeEmbeddings
    sys.modules["diffusers.models.transformers.transformer_glm_image"] = glm_image_module

from vllm_omni.diffusion.cache.teacache.coefficient_estimator import (
    DataCollectionHook,
    TeaCacheCoefficientEstimator,
)
from vllm_omni.diffusion.cache.teacache.config import _MODEL_COEFFICIENTS, TeaCacheConfig
from vllm_omni.diffusion.cache.teacache.extractors import extract_glmimage_context, get_extractor
from vllm_omni.diffusion.request import OmniDiffusionRequest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_data_collection_hook_new_forward_casts_bfloat16_before_numpy():
    hidden_out = torch.tensor([[5.0, 6.0]], dtype=torch.bfloat16)
    encoder_out = torch.tensor([[7.0, 8.0]], dtype=torch.bfloat16)
    ctx = SimpleNamespace(
        modulated_input=torch.tensor([[1.0, 2.0]], dtype=torch.bfloat16),
        hidden_states=torch.tensor([[3.0, 4.0]], dtype=torch.bfloat16),
        encoder_hidden_states=torch.tensor([[0.0, 0.0]], dtype=torch.bfloat16),
        run_transformer_blocks=lambda: (hidden_out, encoder_out),
        postprocess=Mock(side_effect=lambda h: ("ok", h.clone())),
    )

    hook = DataCollectionHook("GlmImageTransformer2DModel")
    hook.extractor_fn = lambda module, *args, **kwargs: ctx

    result = hook.new_forward(object())

    assert result[0] == "ok"
    ctx.postprocess.assert_called_once()
    postprocess_hidden = ctx.postprocess.call_args.args[0]
    assert torch.equal(postprocess_hidden, hidden_out)
    assert torch.equal(ctx.hidden_states, hidden_out)
    assert torch.equal(ctx.encoder_hidden_states, encoder_out)

    assert len(hook.current_trajectory) == 1
    modulated_np, output_np = hook.current_trajectory[0]
    assert modulated_np.dtype == np.float32
    assert output_np.dtype == np.float32
    np.testing.assert_allclose(modulated_np, np.array([[1.0, 2.0]], dtype=np.float32))
    np.testing.assert_allclose(output_np, np.array([[5.0, 6.0]], dtype=np.float32))


def test_collect_from_prompt_builds_request_and_appends_trajectory():
    estimator = TeaCacheCoefficientEstimator.__new__(TeaCacheCoefficientEstimator)
    estimator.hook = Mock()
    estimator.pipeline = Mock()
    estimator.collected_data = []
    trajectory = [(np.array([1.0], dtype=np.float32), np.array([2.0], dtype=np.float32))]
    estimator.hook.stop_collection.return_value = trajectory

    estimator.collect_from_prompt("hello", num_inference_steps=7, seed=123)

    estimator.hook.start_collection.assert_called_once_with()
    estimator.hook.stop_collection.assert_called_once_with()
    estimator.pipeline.forward.assert_called_once()

    req = estimator.pipeline.forward.call_args.args[0]
    assert isinstance(req, OmniDiffusionRequest)
    assert req.prompts == ["hello"]
    assert req.sampling_params.num_inference_steps == 7
    assert req.sampling_params.seed == 123
    assert estimator.collected_data == [trajectory]


def test_collect_from_prompt_skips_empty_trajectory():
    estimator = TeaCacheCoefficientEstimator.__new__(TeaCacheCoefficientEstimator)
    estimator.hook = Mock()
    estimator.pipeline = Mock()
    estimator.collected_data = []
    estimator.hook.stop_collection.return_value = []

    estimator.collect_from_prompt("hello")

    req = estimator.pipeline.forward.call_args.args[0]
    assert req.prompts == ["hello"]
    assert req.sampling_params.num_inference_steps == 20
    assert req.sampling_params.seed == 42
    assert estimator.collected_data == []


def test_get_extractor_returns_glmimage_extractor():
    assert get_extractor("GlmImageTransformer2DModel") is extract_glmimage_context


def test_teacache_config_uses_glmimage_default_coefficients():
    config = TeaCacheConfig(transformer_type="GlmImageTransformer2DModel", coefficients=None)
    assert config.coefficients == _MODEL_COEFFICIENTS["GlmImageTransformer2DModel"]
