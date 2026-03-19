# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import torch

from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni import Qwen3OmniMoeForConditionalGeneration


def _make_model():
    model = object.__new__(Qwen3OmniMoeForConditionalGeneration)
    model.talker = SimpleNamespace(
        text_projection=lambda x: x + 10,
        num_code_groups=16,
    )
    model.tts_eos_embed = torch.tensor([[100.0, 101.0]], dtype=torch.bfloat16)
    model.tts_pad_embed = torch.tensor([[200.0, 201.0]], dtype=torch.bfloat16)
    model.config = SimpleNamespace(im_end_token_id=151645)
    return model


def test_async_decode_emits_single_eos_then_pad_steps():
    model = _make_model()
    device = torch.device("cpu")

    update_dict = {}
    text_step = model._thinker_decode_to_talker_decode(
        {
            "cached_thinker_decode_embeddings": torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16),
            "num_processed_tokens": 2,
            "thinker_output_token_ids": [11, 12, 13],
            "finished": True,
        },
        device,
        update_dict,
    )

    assert torch.equal(text_step, model.tts_eos_embed)
    assert update_dict["finished_flag"] is True
    assert update_dict["run_talker_mtp"] is True
    assert update_dict["num_processed_tokens_delta"] == 0

    update_dict = {}
    text_step = model._thinker_decode_to_talker_decode(
        {
            "cached_thinker_decode_embeddings": torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16),
            "num_processed_tokens": 3,
            "thinker_output_token_ids": [11, 12, 13],
            "finished": True,
            "finished_flag": True,
        },
        device,
        update_dict,
    )

    assert torch.equal(text_step, model.tts_pad_embed)
    assert update_dict["run_talker_mtp"] is True
    assert update_dict["num_processed_tokens_delta"] == 0


def test_async_decode_consumes_cached_embeddings_before_eos():
    model = _make_model()
    device = torch.device("cpu")
    update_dict = {}

    text_step = model._thinker_decode_to_talker_decode(
        {
            "cached_thinker_decode_embeddings": torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16),
            "num_processed_tokens": 1,
            "thinker_output_token_ids": [11, 12, 13],
            "finished": False,
        },
        device,
        update_dict,
    )

    assert torch.equal(text_step, torch.tensor([13.0, 14.0], dtype=torch.bfloat16))
    assert update_dict["run_talker_mtp"] is True
    assert update_dict["num_processed_tokens_delta"] == 1


def test_async_decode_skips_first_decode_embedding_already_used_by_prefill():
    model = _make_model()
    device = torch.device("cpu")

    update_dict = {}
    text_step = model._thinker_decode_to_talker_decode(
        {
            "thinker_decode_embeddings": torch.tensor([[1.0, 2.0]], dtype=torch.bfloat16),
            "num_processed_tokens": 0,
            "thinker_output_token_ids": [11],
            "finished": False,
        },
        device,
        update_dict,
    )

    assert torch.equal(text_step, model.tts_pad_embed)
    assert update_dict["run_talker_mtp"] is False
    assert update_dict["num_processed_tokens_delta"] == 0
    assert "cached_thinker_decode_embeddings" not in update_dict

    update_dict = {}
    text_step = model._thinker_decode_to_talker_decode(
        {
            "thinker_decode_embeddings": torch.tensor([[3.0, 4.0]], dtype=torch.bfloat16),
            "num_processed_tokens": 0,
            "thinker_output_token_ids": [11, 12],
            "finished": False,
        },
        device,
        update_dict,
    )

    assert torch.equal(text_step, torch.tensor([13.0, 14.0], dtype=torch.bfloat16))
    assert torch.equal(
        update_dict["cached_thinker_decode_embeddings"],
        torch.tensor([[3.0, 4.0]], dtype=torch.bfloat16),
    )
    assert update_dict["run_talker_mtp"] is True
    assert update_dict["num_processed_tokens_delta"] == 1


def test_async_decode_uses_tail_when_runtime_returns_full_prefix():
    model = _make_model()
    device = torch.device("cpu")
    update_dict = {}

    text_step = model._thinker_decode_to_talker_decode(
        {
            "thinker_decode_embeddings": torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16),
            "num_processed_tokens": 0,
            "thinker_output_token_ids": [11, 12],
            "finished": False,
        },
        device,
        update_dict,
    )

    assert torch.equal(text_step, torch.tensor([13.0, 14.0], dtype=torch.bfloat16))
    assert torch.equal(
        update_dict["cached_thinker_decode_embeddings"],
        torch.tensor([[3.0, 4.0]], dtype=torch.bfloat16),
    )


def test_async_decode_excludes_terminal_token_from_consume_steps():
    model = _make_model()
    device = torch.device("cpu")

    update_dict = {}
    text_step = model._thinker_decode_to_talker_decode(
        {
            "thinker_decode_embeddings": torch.tensor([[3.0, 4.0]], dtype=torch.bfloat16),
            "num_processed_tokens": 0,
            "thinker_output_token_ids": [3430, 23649, 151645],
            "finished": True,
        },
        device,
        update_dict,
    )

    assert torch.equal(text_step, torch.tensor([13.0, 14.0], dtype=torch.bfloat16))
    assert torch.equal(
        update_dict["cached_thinker_decode_embeddings"],
        torch.tensor([[3.0, 4.0]], dtype=torch.bfloat16),
    )
    assert update_dict["run_talker_mtp"] is True
    assert update_dict["num_processed_tokens_delta"] == 1

    update_dict = {}
    text_step = model._thinker_decode_to_talker_decode(
        {
            "cached_thinker_decode_embeddings": torch.tensor([[3.0, 4.0]], dtype=torch.bfloat16),
            "num_processed_tokens": 1,
            "thinker_output_token_ids": [3430, 23649, 151645],
            "finished": True,
        },
        device,
        update_dict,
    )

    assert torch.equal(text_step, model.tts_eos_embed)
    assert update_dict["finished_flag"] is True
    assert update_dict["run_talker_mtp"] is True
    assert update_dict["num_processed_tokens_delta"] == 0
