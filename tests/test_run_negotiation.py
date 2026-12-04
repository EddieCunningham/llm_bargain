"""Tests for the llm_bargain/run_negotiation.py script.

The script runs end to end on a one-item catalog, with a chat model that quits on its first turn in
place of the vLLM server, so the test needs no data, network, or GPU.
"""

import json
import pdb
import runpy
import sys

import pandas as pd
import pytest

import llm_bargain.item as item_module
import llm_bargain.model as model_module


class QuittingChatModel(model_module.AbstractChatModel):
  """Answers every turn with a single quit_negotiation call."""

  def __init__(self, base_url, api_key, model_name, **kwargs):
    self.model_name = model_name

  def apply_chat_template(self, messages, tools):
    return ""

  def generate_from_context(self, context, seed=None):
    return ""

  def parse_response(self, context, response, tools):
    call = {"type": "function", "function": {"name": "quit_negotiation", "arguments": {}}}
    return {"role": "assistant", "content": "", "tool_calls": [call]}


def test_run_negotiation_builds_the_item_from_a_row_of_the_item_dataset(monkeypatch, tmp_path):
  # get_item_dataset rows hold the ListedItem fields, so the script must not read them as raw Amazon records.
  catalog = pd.DataFrame([dict(
    name="Schwinn mountain bike", description="21 speeds.", features="", image_url="",
    lowest_price=75.0, highest_price=150.0, source="craigslist", split="test",
  )])
  monkeypatch.setattr(item_module, "get_item_dataset", lambda: catalog)
  monkeypatch.setattr(item_module, "fetch_image", lambda url: (_ for _ in ()).throw(OSError("no network in tests")))
  monkeypatch.setattr(model_module, "VLLMQwen3p5ChatModel", QuittingChatModel)
  monkeypatch.setattr(pdb, "set_trace", lambda *args, **kwargs: None)
  monkeypatch.setattr(sys, "argv", ["run_negotiation", "--item", "0", "--num-simulations", "1", "--output-dir", str(tmp_path)])

  # runpy runs a fresh copy of the script, so a copy imported by another test must not linger.
  monkeypatch.delitem(sys.modules, "llm_bargain.run_negotiation", raising=False)
  runpy.run_module("llm_bargain.run_negotiation", run_name="__main__")

  saved = json.loads((tmp_path / "item.json").read_text())
  assert (saved["name"], saved["lowest_price"], saved["highest_price"]) == ("Schwinn mountain bike", 75.0, 150.0)


def test_main_runs_many_settings_in_one_process_and_loads_the_dataset_and_models_once(monkeypatch, tmp_path):
  import llm_bargain.run_negotiation as run_negotiation
  catalog = pd.DataFrame([dict(
    name=f"item {i}", description="", features="", image_url="",
    lowest_price=10.0*(i + 1), highest_price=20.0*(i + 1), source="craigslist", split="test",
  ) for i in range(2)])
  loads = []
  built = []

  def counting_dataset():
    loads.append(1)
    return catalog

  def counting_model(**kwargs):
    built.append(kwargs["model_name"])
    return QuittingChatModel(**kwargs)

  monkeypatch.setattr(run_negotiation, "get_item_dataset", counting_dataset)
  monkeypatch.setattr(run_negotiation, "VLLMQwen3p5ChatModel", counting_model)
  monkeypatch.setattr(run_negotiation, "fetch_image", lambda url: (_ for _ in ()).throw(ValueError("no image")))
  run_negotiation.load_item_dataset.cache_clear()
  run_negotiation.make_model.cache_clear()

  for i in range(2):
    run_negotiation.main([
      "--item", str(i), "--num-simulations", "1", "--output-dir", str(tmp_path / f"item{i}"),
      "--seller-model", "Qwen/Qwen3.5-0.8B", "--buyer-model", "Qwen/Qwen3.5-4B",
      "--seller-base-url", "http://a:8000/v1", "--buyer-base-url", "http://b:8001/v1",
    ])
  run_negotiation.load_item_dataset.cache_clear()
  run_negotiation.make_model.cache_clear()

  # Each call negotiates over its own item, from a dataset and models built once.
  assert [json.loads((tmp_path / f"item{i}" / "item.json").read_text())["name"] for i in range(2)] == ["item 0", "item 1"]
  assert len(loads) == 1
  assert sorted(built) == ["Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-4B"]


def test_the_prompts_suggest_a_turn_target_and_do_not_say_the_negotiation_stops(monkeypatch, tmp_path):
  # The prompts advise closing within --max_rounds turns. They do not say that the environment stops there.
  import llm_bargain.run_negotiation as run_negotiation
  catalog = pd.DataFrame([dict(
    name="Schwinn mountain bike", description="21 speeds.", features="", image_url="",
    lowest_price=75.0, highest_price=150.0, source="craigslist", split="test",
  )])
  monkeypatch.setattr(run_negotiation, "get_item_dataset", lambda: catalog)
  monkeypatch.setattr(run_negotiation, "VLLMQwen3p5ChatModel", QuittingChatModel)
  monkeypatch.setattr(run_negotiation, "fetch_image", lambda url: (_ for _ in ()).throw(ValueError("no image")))
  run_negotiation.load_item_dataset.cache_clear()
  run_negotiation.make_model.cache_clear()
  run_negotiation.main(["--item", "0", "--num-simulations", "1", "--max_rounds", "6", "--output-dir", str(tmp_path)])
  run_negotiation.load_item_dataset.cache_clear()
  run_negotiation.make_model.cache_clear()

  for role in ("seller", "buyer"):
    system_prompt = json.loads((tmp_path / "sim_000" / f"{role}_messages.json").read_text())[0]["content"]
    assert "Aim to close the deal within 6 turns" in system_prompt
    assert "10 turns" not in system_prompt
    assert "gives the turn number" in system_prompt
    for phrase in ("ends after", "will end", "turn limit", "turns left", "last turn"):
      assert phrase not in system_prompt


def test_the_prompts_state_the_call_cap_that_the_agent_enforces():
  import inspect
  from pathlib import Path
  import llm_bargain.agent as agent_module
  cap = inspect.signature(agent_module.Agent.__init__).parameters["max_tool_calls"].default
  for role in ("seller", "buyer"):
    text = (Path(agent_module.__file__).parent / "prompts" / f"{role}_system_prompt.txt").read_text()
    assert f"at most {cap} tool calls" in text
    # wait_for_response is outside the cap, and the prompt has to say so.
    assert "besides wait_for_response" in text


@pytest.mark.parametrize("flags, shown", [([], True), (["--status-text"], True), (["--no-status-text"], False)])
def test_the_status_line_and_the_prompt_sentence_about_it_go_together(monkeypatch, tmp_path, flags, shown):
  # A prompt that describes a bracketed line must come with observations that carry one, and the reverse.
  import llm_bargain.run_negotiation as run_negotiation
  catalog = pd.DataFrame([dict(
    name="Schwinn mountain bike", description="21 speeds.", features="", image_url="",
    lowest_price=75.0, highest_price=150.0, source="craigslist", split="test",
  )])
  monkeypatch.setattr(run_negotiation, "get_item_dataset", lambda: catalog)
  monkeypatch.setattr(run_negotiation, "VLLMQwen3p5ChatModel", QuittingChatModel)
  monkeypatch.setattr(run_negotiation, "fetch_image", lambda url: (_ for _ in ()).throw(ValueError("no image")))
  run_negotiation.load_item_dataset.cache_clear()
  run_negotiation.make_model.cache_clear()
  run_negotiation.main(["--item", "0", "--num-simulations", "1", "--max_rounds", "6", "--output-dir", str(tmp_path)] + flags)
  run_negotiation.load_item_dataset.cache_clear()
  run_negotiation.make_model.cache_clear()

  for role in ("seller", "buyer"):
    path = tmp_path / "sim_000" / f"{role}_messages.json"
    if not path.exists():
      continue
    messages = json.loads(path.read_text())
    system_prompt = messages[0]["content"]
    assert ("square brackets" in system_prompt) == shown
    # The turn target is advice that stands with or without the status line.
    assert "Aim to close the deal within 6 turns" in system_prompt
    assert "\n\n\n" not in system_prompt
    observations = [m["content"] for m in messages if m["role"] == "user"]
    for observation in observations:
      assert ("[Turn " in observation) == shown
  # The seller always plays the opening turn, so at least its observation was checked.
  assert len(json.loads((tmp_path / "sim_000" / "seller_messages.json").read_text())) > 1
  assert json.loads((tmp_path / "config.json").read_text())["status_text"] is shown
