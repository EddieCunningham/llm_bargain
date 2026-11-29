"""Tests for the tool-call loop in Agent.take_turn in llm_bargain/agent.py.

A stub model stands in for Qwen3.5 and returns scripted completions written in Qwen's tool-call
format. The tokenizer is the real Qwen3.5 tokenizer from the local Hugging Face cache with the
response template that agent.py installs in its __main__ block, copied here because that block
does not run on import. The tools are the simulator's own, so rule violations raise the real
ToolUsageError.
"""

import pytest
import torch

from llm_bargain.item import ListedItem
from llm_bargain.agent import Agent
from llm_bargain.engine import NegotiationSimulator, ToolType

ITEM = ListedItem("Used Laptop", "desc", "feat", "https://example.invalid/x.jpg", 800.0, 1500.0, 1400.0)

EOS_TOKENS = ["<|im_end|>", "<|endoftext|>"]
QWEN_RESPONSE_TEMPLATE = {
  "defaults": {"role": "assistant"},
  "start_anchor": "<|im_start|>assistant\n",
  "fields": {
    "reasoning_content": {"open": "<think>", "close": "</think>"},
    "content": {"close": EOS_TOKENS, "repeats": True, "join": "\n"},
    "tool_calls": {
      "open_pattern": r"<tool_call>\s*<function=(?P<name>[^>\s]+)>",
      "close_pattern": r"</function>\s*</tool_call>",
      "content": "xml-inline",
      "content_args": {"tag_pattern": r"<parameter=(?P<key>[^>\s]+)>\n?(?P<value>.*?)\n?</parameter>"},
      "transform": {"type": "function", "function": {"name": "{name}", "arguments": "{content}"}},
      "repeats": True,
    },
  },
}


@pytest.fixture(scope="module")
def tokenizer():
  transformers = pytest.importorskip("transformers")
  try:
    tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B", local_files_only=True)
  except OSError:
    pytest.skip("Qwen3.5-0.8B tokenizer is not in the local Hugging Face cache")
  tok.response_template = QWEN_RESPONSE_TEMPLATE
  return tok


class ScriptedModel:
  """Appends the next scripted completion to the prompt, the way generate returns prompt plus continuation."""

  device = torch.device("cpu")

  def __init__(self, tokenizer, completions):
    self.tokenizer = tokenizer
    self.completions = list(completions)
    self.prompts = []

  def generate(self, input_ids, attention_mask=None, max_new_tokens=None, **kwargs):
    self.prompts.append(self.tokenizer.decode(input_ids[0]))
    assert self.completions, "take_turn asked for more completions than the test scripted"
    text = self.completions.pop(0) + "<|im_end|>"
    continuation = self.tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"]
    return torch.cat([input_ids, continuation], dim=-1)


def call(name, **parameters):
  body = "".join(f"<parameter={key}>\n{value}\n</parameter>\n" for key, value in parameters.items())
  return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


def setup(tokenizer, completions, **kwargs):
  """A seller with a scripted model, inside a fresh simulator with no offers yet."""
  model = ScriptedModel(tokenizer, completions)
  seller = Agent("seller", 900.0, True, tokenizer, model, "You are a seller.", **kwargs)
  buyer = Agent("buyer", 1200.0, False, tokenizer, None, "You are a buyer.")
  simulator = NegotiationSimulator(buyer, seller, ITEM)
  return seller, model, simulator


def queued_offers(simulator):
  return [event.data["price"] for _, _, event in sorted(simulator.event_queue) if event.tool_type == ToolType.MAKE_OFFER]


def tool_call_names(message):
  return [tc["function"]["name"] for tc in message.get("tool_calls", [])]


########################################################################################################


def test_a_reply_with_no_tool_call_ends_the_turn(tokenizer):
  seller, model, simulator = setup(tokenizer, ["Let me think about it."])
  seller.take_turn("Would you take $1,000?", simulator.get_tools_for(seller))
  assert len(model.prompts) == 1
  assert seller.messages[-1]["role"] == "assistant"
  assert seller.messages[-1]["content"] == "Let me think about it."


def test_a_tool_error_is_retried_once_by_default(tokenizer):
  seller, model, simulator = setup(tokenizer, [call("respond_to_offer", response="true"), call("make_offer", price=1400)])
  seller.take_turn("A buyer is interested.", simulator.get_tools_for(seller))
  assert len(model.prompts) == 2
  assert queued_offers(simulator) == [1400]
  # The retry prompt shows the failed call followed by its error.
  assert "There is no offer from the other party to respond to" in model.prompts[1]


def test_an_error_before_a_successful_call_is_still_retried(tokenizer):
  completions = [call("respond_to_offer", response="true") + "\n" + call("send_message", content="Hi."), call("make_offer", price=1400)]
  seller, model, simulator = setup(tokenizer, completions)
  seller.take_turn("A buyer is interested.", simulator.get_tools_for(seller))
  assert len(model.prompts) == 2
  assert queued_offers(simulator) == [1400]
  # Both calls of the first completion ran, so both stay in the history with their results.
  assert tool_call_names(seller.messages[2]) == ["respond_to_offer", "send_message"]
  assert [m["role"] for m in seller.messages[3:5]] == ["tool", "tool"]


def test_wait_for_response_does_not_stop_a_retry(tokenizer):
  completions = [call("make_offer", price=-5) + "\n" + call("wait_for_response"), call("make_offer", price=1400)]
  seller, model, simulator = setup(tokenizer, completions)
  seller.take_turn("A buyer is interested.", simulator.get_tools_for(seller))
  assert len(model.prompts) == 2
  assert queued_offers(simulator) == [1400]


def test_a_message_after_quitting_sends_but_an_offer_is_rejected(tokenizer):
  first = call("quit_negotiation") + "\n" + call("send_message", content="Too low for me.") + "\n" + call("make_offer", price=1400)
  seller, _, simulator = setup(tokenizer, [first, ""], max_tool_calls=5)
  seller.take_turn("Final offer is $500.", simulator.get_tools_for(seller))
  queued = [event.tool_type for _, _, event in sorted(simulator.event_queue)]
  assert queued == [ToolType.QUIT_NEGOTIATION, ToolType.SEND_MESSAGE]
  tool_results = [m["content"] for m in seller.messages if m["role"] == "tool"]
  assert "The negotiation has ended" in tool_results[2]


def test_max_generation_per_turn_counts_generate_calls(tokenizer):
  one_error = call("make_offer", price=-5)
  completions = [one_error, one_error, call("make_offer", price=1400)]
  seller, model, simulator = setup(tokenizer, completions, max_tool_calls=10, max_generation_per_turn=2)
  seller.take_turn("A buyer is interested.", simulator.get_tools_for(seller))
  assert len(model.prompts) == 2
  assert queued_offers(simulator) == []


def test_calls_past_the_cap_are_dropped_from_the_history(tokenizer):
  four_messages = "\n".join(call("send_message", content=f"Message {k}.") for k in range(4))
  seller, _, simulator = setup(tokenizer, [four_messages], max_tool_calls=3)
  seller.take_turn("A buyer is interested.", simulator.get_tools_for(seller))
  assert len(seller.messages[2]["tool_calls"]) == 3
  assert sum(m["role"] == "tool" for m in seller.messages) == 3


def test_the_tool_call_cap_covers_the_whole_turn(tokenizer):
  first = call("make_offer", price=1400) + "\n" + call("send_message", content="Great laptop.") + "\n" + call("respond_to_offer", response="true")
  seller, model, simulator = setup(tokenizer, [first, call("make_offer", price=1300)], max_tool_calls=3)
  seller.take_turn("A buyer is interested.", simulator.get_tools_for(seller))
  assert len(model.prompts) == 1
  assert queued_offers(simulator) == [1400]
  assert sum(m["role"] == "tool" for m in seller.messages) == 3


def test_unknown_tools_and_bad_argument_names_become_errors(tokenizer):
  completions = [call("teleport"), call("make_offer", amount=1400), call("make_offer", price=1400)]
  seller, _, simulator = setup(tokenizer, completions, max_generation_per_turn=3)
  seller.take_turn("A buyer is interested.", simulator.get_tools_for(seller))
  tool_results = [m["content"] for m in seller.messages if m["role"] == "tool"]
  assert "teleport" in tool_results[0]
  assert "unexpected keyword argument 'amount'" in tool_results[1]
  assert queued_offers(simulator) == [1400]
  assert len(seller.tool_errors) == 2
