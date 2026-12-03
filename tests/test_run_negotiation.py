"""Tests for the llm_bargain/run_negotiation.py script.

The script runs end to end on a one-item catalog, with a chat model that quits on its first turn in
place of the vLLM server, so the test needs no data, network, or GPU.
"""

import json
import pdb
import runpy
import sys

import pandas as pd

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

  runpy.run_module("llm_bargain.run_negotiation", run_name="__main__")

  saved = json.loads((tmp_path / "item.json").read_text())
  assert (saved["name"], saved["lowest_price"], saved["highest_price"]) == ("Schwinn mountain bike", 75.0, 150.0)
