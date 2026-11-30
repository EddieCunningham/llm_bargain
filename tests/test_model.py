"""Tests that both chat model backends in llm_bargain/model.py sample with Qwen3p5ChatModel.SAMPLING_PARAMS.

Neither test loads model weights or contacts a server. The HF test swaps in a stub model that records
the generate arguments. The vLLM test points the real OpenAI client at an httpx2 mock transport, so it
checks the JSON body that would reach the vLLM server.
"""

import json

import httpx2
import pytest
import torch
from openai import OpenAI

from llm_bargain.model import Qwen3p5ChatModel, VLLMQwen3p5ChatModel


class FakeTokenizer:
  """Returns a two-token prompt and decodes any ids to a fixed reply."""

  def __call__(self, context, add_special_tokens, return_tensors):
    class Batch(dict):
      def to(self, device):
        return self
    return Batch(input_ids=torch.tensor([[1, 2]]), attention_mask=torch.tensor([[1, 1]]))

  def decode(self, ids, skip_special_tokens):
    return "reply<|im_end|>"


class RecordingModel:
  device = torch.device("cpu")

  def __init__(self):
    self.calls = []

  def generate(self, **kwargs):
    self.calls.append(kwargs)
    return torch.tensor([[1, 2, 3]])


def test_hf_backend_samples_with_the_shared_params():
  model = object.__new__(Qwen3p5ChatModel)
  model.tokenizer = FakeTokenizer()
  model.model = RecordingModel()
  model.max_new_tokens = 7

  assert model.generate_from_context("prompt") == "reply<|im_end|>"

  (kwargs,) = model.model.calls
  assert kwargs["do_sample"] is True
  assert kwargs["max_new_tokens"] == 7
  for key, value in Qwen3p5ChatModel.SAMPLING_PARAMS.items():
    assert kwargs[key] == value


def test_vllm_backend_sends_the_shared_params_to_the_server():
  bodies = []

  def handler(request):
    bodies.append(json.loads(request.content))
    return httpx2.Response(200, json={
      "id": "cmpl-0", "object": "text_completion", "created": 0, "model": "Qwen/Qwen3.5-4B",
      "choices": [{"index": 0, "text": "reply<|im_end|>", "finish_reason": "stop", "logprobs": None}],
    })

  model = object.__new__(VLLMQwen3p5ChatModel)
  model.client = OpenAI(base_url="http://server/v1", api_key="k", http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))
  model.model_name = "Qwen/Qwen3.5-4B"
  model.max_new_tokens = 7
  model.eos_token_ids = [10, 11]

  assert model.generate_from_context("prompt") == "reply<|im_end|>"

  (body,) = bodies
  assert body["prompt"] == "prompt"
  assert body["max_tokens"] == 7
  assert body["stop_token_ids"] == [10, 11]
  for key, value in Qwen3p5ChatModel.SAMPLING_PARAMS.items():
    assert body[key] == value


def test_hf_backend_seeds_torch_before_sampling():
  model = object.__new__(Qwen3p5ChatModel)
  model.tokenizer = FakeTokenizer()
  model.model = RecordingModel()
  model.max_new_tokens = 7

  model.generate_from_context("prompt", seed=1234)
  assert torch.initial_seed() == 1234


def test_vllm_backend_sends_the_seed_to_the_server():
  bodies = []

  def handler(request):
    bodies.append(json.loads(request.content))
    return httpx2.Response(200, json={
      "id": "cmpl-0", "object": "text_completion", "created": 0, "model": "Qwen/Qwen3.5-4B",
      "choices": [{"index": 0, "text": "reply<|im_end|>", "finish_reason": "stop", "logprobs": None}],
    })

  model = object.__new__(VLLMQwen3p5ChatModel)
  model.client = OpenAI(base_url="http://server/v1", api_key="k", http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))
  model.model_name = "Qwen/Qwen3.5-4B"
  model.max_new_tokens = 7
  model.eos_token_ids = [10, 11]

  model.generate_from_context("prompt", seed=99)
  model.generate_from_context("prompt")

  assert bodies[0]["seed"] == 99
  assert bodies[1].get("seed") is None
