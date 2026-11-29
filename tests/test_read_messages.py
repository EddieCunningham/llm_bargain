"""Tests for Agent.read_messages in llm_bargain/agent.py.

read_messages only reads agent.messages, so the agent is built without a tokenizer or model.
"""

from llm_bargain.agent import Agent


def make_agent(messages):
  agent = Agent("seller", 900.0, True, tokenizer=None, model=None, system_prompt="You are a seller.")
  agent.messages += messages
  return agent


def call(name, **arguments):
  return {"type": "function", "function": {"name": name, "arguments": arguments}}


def test_a_full_turn_reads_in_order():
  agent = make_agent([
    {"role": "user", "content": "A buyer is interested."},
    {
      "role": "assistant",
      "reasoning_content": "\nI should anchor high.\n",
      "content": "Opening now.",
      "tool_calls": [call("send_message", content="Great laptop."), call("make_offer", price=1400.0)],
    },
    {"role": "tool", "content": "Message sent."},
    {"role": "tool", "content": "You offered $1,400.00."},
  ])
  assert agent.read_messages() == (
    "=== SYSTEM ===\nYou are a seller.\n\n"
    "=== USER ===\nA buyer is interested.\n\n"
    "=== ASSISTANT (seller) ===\n"
    "[thinking]\nI should anchor high.\n"
    "[reply]\nOpening now.\n"
    "[tool call] send_message(content='Great laptop.')\n"
    "[tool call] make_offer(price=1400.0)\n\n"
    "=== TOOL RESULT (send_message) ===\nMessage sent.\n\n"
    "=== TOOL RESULT (make_offer) ===\nYou offered $1,400.00.\n"
  )


def test_tool_results_are_labeled_by_the_latest_assistant_message():
  agent = make_agent([
    {"role": "assistant", "content": "", "tool_calls": [call("make_offer", price=1400.0)]},
    {"role": "tool", "content": "You offered $1,400.00."},
    {"role": "assistant", "content": "", "tool_calls": [call("wait_for_response")]},
    {"role": "tool", "content": "Waiting."},
  ])
  text = agent.read_messages()
  assert "=== TOOL RESULT (make_offer) ===\nYou offered $1,400.00." in text
  assert "=== TOOL RESULT (wait_for_response) ===\nWaiting." in text
  assert "[tool call] wait_for_response()" in text


def test_missing_fields_and_string_arguments_still_read():
  agent = make_agent([
    {"role": "assistant", "content": None},
    {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "make_offer", "arguments": '{"price": 1400}'}}]},
    {"role": "tool", "content": "You offered $1,400.00."},
    {"role": "tool", "content": "Stray result."},
  ])
  text = agent.read_messages()
  assert "=== ASSISTANT (seller) ===\n(empty)" in text
  assert '[tool call] make_offer({"price": 1400})' in text
  assert "=== TOOL RESULT (unknown call) ===\nStray result." in text


def test_filename_saves_the_same_text(tmp_path):
  agent = make_agent([{"role": "user", "content": "Hi."}])
  path = tmp_path / "logs" / "seller.txt"
  text = agent.read_messages(filename=str(path))
  assert path.read_text() == text
  assert agent.read_messages() == text
