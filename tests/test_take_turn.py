"""Tests for the tool-call loop in Agent.take_turn in llm_bargain/agent.py.

A scripted chat model stands in for Qwen3.5 and returns completions written in Qwen's tool-call
format. It keeps the real apply_chat_template and parse_response of Qwen3p5ChatModel, with the
real Qwen3.5 tokenizer from the local Hugging Face cache and the response template from
llm_bargain/model.py. The tools are the simulator's own, so rule violations raise the real
ToolUsageError.
"""

import pytest

from llm_bargain.item import ListedItem
from llm_bargain.agent import Agent
from llm_bargain.engine import NegotiationSimulator, ToolType
from llm_bargain.engine import Offer
from llm_bargain.model import Qwen3p5ChatModel

ITEM = ListedItem("Used Laptop", "desc", "feat", "https://example.invalid/x.jpg", 800.0, 1500.0)


@pytest.fixture(scope="module")
def tokenizer():
  transformers = pytest.importorskip("transformers")
  try:
    tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B", local_files_only=True)
  except OSError:
    pytest.skip("Qwen3.5-0.8B tokenizer is not in the local Hugging Face cache")
  tok.response_template = Qwen3p5ChatModel.QWEN_RESPONSE_TEMPLATE
  return tok


class ScriptedChatModel(Qwen3p5ChatModel):
  """Returns the next scripted completion, closed with <|im_end|> the way a real generation ends."""

  def __init__(self, tokenizer, completions):
    self.tokenizer = tokenizer
    self.enable_thinking = False
    self.completions = list(completions)
    self.prompts = []
    self.seeds = []

  def generate_from_context(self, context, seed=None):
    self.prompts.append(context)
    self.seeds.append(seed)
    assert self.completions, "take_turn asked for more completions than the test scripted"
    return self.completions.pop(0) + "<|im_end|>"


def call(name, **parameters):
  body = "".join(f"<parameter={key}>\n{value}\n</parameter>\n" for key, value in parameters.items())
  return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


def setup(tokenizer, completions, **kwargs):
  """A seller with a scripted model, inside a fresh simulator with no offers yet."""
  model = ScriptedChatModel(tokenizer, completions)
  seller = Agent("seller", 900.0, True, model, "You are a seller.", **kwargs)
  buyer = Agent("buyer", 1200.0, False, None, "You are a buyer.")
  simulator = NegotiationSimulator(buyer, seller, ITEM)
  return seller, model, simulator


def queued_offers(simulator):
  return [event.data["price"] for _, _, event in sorted(simulator.event_queue) if event.tool_type == ToolType.MAKE_OFFER]


def tool_call_names(message):
  return [tc["function"]["name"] for tc in message.get("tool_calls", [])]


########################################################################################################


# Change. A reply with no tool call no longer ends the turn. The reply stays in the history, the
# model is told that it called no tool, and the turn goes on until the model waits.
# def test_a_reply_with_no_tool_call_ends_the_turn(tokenizer):
#   seller, model, simulator = setup(tokenizer, ["Let me think about it."])
#   seller.take_turn("Would you take $1,000?", simulator.get_tools_for(seller))
#   assert len(model.prompts) == 1
#   assert seller.messages[-1]["role"] == "assistant"
#   assert seller.messages[-1]["content"] == "Let me think about it."
def test_a_reply_with_no_tool_call_stays_in_the_history_and_does_not_end_the_turn(tokenizer):
  seller, model, simulator = setup(tokenizer, ["Let me think about it.", call("wait_for_response")])
  seller.take_turn("Would you take $1,000?", simulator.get_tools_for(seller))
  assert len(model.prompts) == 2
  assert seller.messages[2]["role"] == "assistant"
  assert seller.messages[2]["content"] == "Let me think about it."
  assert seller.messages[3]["role"] == "user"


# Change. The turn lasts until the model waits, so the script ends with a wait_for_response, and
# the respond_to_offer tool takes the price of the offer it answers.
# def test_a_tool_error_is_retried_once_by_default(tokenizer):
#   seller, model, simulator = setup(tokenizer, [call("respond_to_offer", response="true"), call("make_offer", price=1400)])
#   seller.take_turn("A buyer is interested.", simulator.get_tools_for(seller))
#   assert len(model.prompts) == 2
#   assert queued_offers(simulator) == [1400]
def test_a_tool_error_is_shown_to_the_model_and_the_turn_goes_on(tokenizer):
  completions = [call("respond_to_offer", response="true", price=1000), call("make_offer", price=1400), call("wait_for_response")]
  seller, model, simulator = setup(tokenizer, completions)
  seller.take_turn("A buyer is interested.", simulator.get_tools_for(seller))
  assert len(model.prompts) == 3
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


# Change. A call past the cap stays in the history with a result that says it was not run.
# test_a_call_past_the_cap_is_not_run_and_the_model_is_told covers the cap.
# def test_calls_past_the_cap_are_dropped_from_the_history(tokenizer):
#   four_messages = "\n".join(call("send_message", content=f"Message {k}.") for k in range(4))
#   seller, _, simulator = setup(tokenizer, [four_messages], max_tool_calls=3)
#   seller.take_turn("A buyer is interested.", simulator.get_tools_for(seller))
#   assert len(seller.messages[2]["tool_calls"]) == 3
#   assert sum(m["role"] == "tool" for m in seller.messages) == 3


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


def test_an_agent_without_a_seed_lets_the_model_pick_its_randomness(tokenizer):
  # Change. A turn lasts until the model waits, so each scripted turn is a single wait_for_response.
  # seller, model, simulator = setup(tokenizer, ["Let me think.", "Still thinking."])
  seller, model, simulator = setup(tokenizer, [call("wait_for_response")]*2)
  seller.take_turn("Hello", simulator.get_tools_for(seller))
  seller.take_turn("Hello again", simulator.get_tools_for(seller))
  assert model.seeds == [None, None]


def test_a_seeded_agent_gives_each_generation_its_own_reproducible_seed(tokenizer):
  def seeds_for(agent_seed):
    # Change. A turn lasts until the model waits, so each scripted turn is a single wait_for_response.
    # seller, model, simulator = setup(tokenizer, ["One.", "Two.", "Three."], seed=agent_seed)
    seller, model, simulator = setup(tokenizer, [call("wait_for_response")]*3, seed=agent_seed)
    for observation in ["a", "b", "c"]:
      seller.take_turn(observation, simulator.get_tools_for(seller))
    return model.seeds

  first = seeds_for(5)
  assert all(isinstance(seed, int) for seed in first)
  assert len(set(first)) == 3
  assert seeds_for(5) == first
  assert seeds_for(6) != first


########################################################################################################
# A turn spans several replies and ends on wait_for_response, an acceptance, a quit, or the call cap


def offered_by_buyer(simulator, price=1000.0):
  """Put a binding buyer offer on the table for the seller to answer."""
  simulator.offer_log.append(Offer(simulator.buyer, price, 1))


def queued_types(simulator):
  return [event.tool_type for _, _, event in sorted(simulator.event_queue)]


def test_a_model_that_makes_one_call_per_reply_still_plays_its_whole_turn(tokenizer):
  # The seller rejects, explains, and counters, each in its own reply. All three belong to one turn.
  completions = [call("respond_to_offer", response="false", price=1000), call("send_message", content="Too low."), call("make_offer", price=1300)]
  seller, model, simulator = setup(tokenizer, completions)
  offered_by_buyer(simulator)
  seller.take_turn("The buyer offered $1,000.00.", simulator.get_tools_for(seller))
  assert len(model.prompts) == 3
  assert queued_types(simulator) == [ToolType.RESPOND_TO_OFFER, ToolType.SEND_MESSAGE, ToolType.MAKE_OFFER]
  assert queued_offers(simulator) == [1300]


def test_wait_for_response_ends_the_turn(tokenizer):
  completions = [call("make_offer", price=1400), call("wait_for_response"), call("make_offer", price=1300)]
  seller, model, simulator = setup(tokenizer, completions)
  seller.take_turn("A buyer is interested.", simulator.get_tools_for(seller))
  assert len(model.prompts) == 2
  assert queued_offers(simulator) == [1400]


def test_accepting_ends_the_turn(tokenizer):
  seller, model, simulator = setup(tokenizer, [call("respond_to_offer", response="true", price=1000), call("send_message", content="Thanks.")])
  offered_by_buyer(simulator)
  seller.take_turn("The buyer offered $1,000.00.", simulator.get_tools_for(seller))
  assert len(model.prompts) == 1
  assert queued_types(simulator) == [ToolType.RESPOND_TO_OFFER]


def test_quitting_ends_the_turn(tokenizer):
  seller, model, simulator = setup(tokenizer, [call("quit_negotiation"), call("send_message", content="Bye.")])
  seller.take_turn("Final offer is $500.", simulator.get_tools_for(seller))
  assert len(model.prompts) == 1
  assert queued_types(simulator) == [ToolType.QUIT_NEGOTIATION]


def test_a_reply_with_no_tool_call_is_told_so_and_the_turn_goes_on(tokenizer):
  # The reply text reaches nobody, so the model is told and gets to act.
  completions = ["I would counter at $1,400.", call("make_offer", price=1400), call("wait_for_response")]
  seller, model, simulator = setup(tokenizer, completions)
  seller.take_turn("A buyer is interested.", simulator.get_tools_for(seller))
  assert len(model.prompts) == 3
  assert "called no tool" in model.prompts[1]
  assert queued_offers(simulator) == [1400]


def test_replies_with_no_tool_call_stop_at_the_generation_limit(tokenizer):
  seller, model, simulator = setup(tokenizer, ["Hmm."]*5, max_generation_per_turn=3)
  seller.take_turn("A buyer is interested.", simulator.get_tools_for(seller))
  assert len(model.prompts) == 3
  assert simulator.event_queue == []


def test_no_reminder_follows_a_reply_without_tools_once_the_turn_is_over(tokenizer):
  # The offer fails after the quit, so the model gets one more reply. The turn is already over, so a plain reply ends it.
  first = call("quit_negotiation") + "\n" + call("make_offer", price=1400)
  seller, model, simulator = setup(tokenizer, [first, "Understood.", "Never asked for."])
  seller.take_turn("Final offer is $500.", simulator.get_tools_for(seller))
  assert len(model.prompts) == 2
  assert seller.messages[-1]["role"] == "assistant"


def test_wait_for_response_does_not_use_up_the_call_cap(tokenizer):
  # Reject, explain, counter, and wait in one reply. The counter must not be squeezed out by the wait.
  reply = "\n".join([
    call("respond_to_offer", response="false", price=1000), call("send_message", content="Too low."),
    call("wait_for_response"), call("make_offer", price=1300),
  ])
  seller, model, simulator = setup(tokenizer, [reply], max_tool_calls=3)
  offered_by_buyer(simulator)
  seller.take_turn("The buyer offered $1,000.00.", simulator.get_tools_for(seller))
  assert len(model.prompts) == 1
  assert queued_offers(simulator) == [1300]
  assert ToolType.WAIT_FOR_RESPONSE in queued_types(simulator)


def test_a_call_past_the_cap_is_not_run_and_the_model_is_told(tokenizer):
  four_messages = "\n".join(call("send_message", content=f"Message {k}.") for k in range(4))
  seller, _, simulator = setup(tokenizer, [four_messages], max_tool_calls=3)
  seller.take_turn("A buyer is interested.", simulator.get_tools_for(seller))
  assert queued_types(simulator) == [ToolType.SEND_MESSAGE]*3
  # Every call keeps its place in the history, and the fourth one's result says it did not run.
  assert len(seller.messages[2]["tool_calls"]) == 4
  tool_results = [m["content"] for m in seller.messages if m["role"] == "tool"]
  assert len(tool_results) == 4
  assert "not run" in tool_results[3]
  assert "You said" in tool_results[2]


def test_a_bad_argument_error_names_the_tool_without_python_internals(tokenizer):
  seller, _, simulator = setup(tokenizer, [call("send_message"), call("wait_for_response")])
  seller.take_turn("A buyer is interested.", simulator.get_tools_for(seller))
  (error,) = [m["content"] for m in seller.messages if m["role"] == "tool" and m["content"].startswith("Tool usage error")]
  assert "send_message() missing 1 required positional argument: 'content'" in error
  assert "<locals>" not in error
  assert "NegotiationSimulator" not in error


def test_a_reply_with_no_tool_call_counts_as_a_tool_error(tokenizer):
  # An agent acts only through tools, so a reply without one breaks the protocol and is recorded.
  from llm_bargain.engine import ToolUsageError
  seller, _, simulator = setup(tokenizer, ["I would counter at $1,400.", "Still thinking.", call("wait_for_response")])
  seller.take_turn("A buyer is interested.", simulator.get_tools_for(seller))
  assert len(seller.tool_errors) == 2
  assert all(isinstance(error, ToolUsageError) for error in seller.tool_errors)


def test_a_plain_reply_once_the_turn_is_over_is_not_a_tool_error(tokenizer):
  # The offer after the quit is the only error. The plain reply that follows it ends a turn that is already over.
  first = call("quit_negotiation") + "\n" + call("make_offer", price=1400)
  seller, _, simulator = setup(tokenizer, [first, "Understood."])
  seller.take_turn("Final offer is $500.", simulator.get_tools_for(seller))
  assert len(seller.tool_errors) == 1
