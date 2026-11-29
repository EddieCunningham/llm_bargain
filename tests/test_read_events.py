"""Tests for NegotiationSimulator.read_events in llm_bargain/engine.py.

Events are created through the simulator's own tool methods and then popped, so they reach
all_events the same way they do during run.
"""

from llm_bargain.item import ListedItem
from llm_bargain.agent import Agent
from llm_bargain.engine import Event, NegotiationSimulator, ToolType

ITEM = ListedItem("Used Laptop", "desc", "feat", "https://example.invalid/x.jpg", 800.0, 1500.0, 1400.0)


def make_simulator():
  seller = Agent("seller", 900.0, True, tokenizer=None, model=None, system_prompt="")
  buyer = Agent("buyer", 1200.0, False, tokenizer=None, model=None, system_prompt="")
  return NegotiationSimulator(buyer, seller, ITEM), buyer, seller


def pop_all(simulator):
  """Pop every queued batch and log its offers, as run does at the end of each turn."""
  while batch := simulator.pop_event_batch():
    simulator.extract_simulation_events(batch)


def test_events_read_in_order_grouped_by_timestamp():
  simulator, buyer, seller = make_simulator()
  simulator.make_offer(seller, 1400.0)
  simulator.send_message(seller, "Great laptop.")
  simulator.wait_for_response(seller)
  simulator.clock = 1
  simulator.make_offer(buyer, 950.0)
  pop_all(simulator)
  simulator.clock = 2
  simulator.respond_to_offer(seller, False)
  simulator.quit_negotiation(seller)
  pop_all(simulator)

  assert simulator.read_events() == (
    "=== t=0 ===\n"
    "seller made an offer of $1,400.00\n"
    'seller said "Great laptop."\n'
    "seller waited for a response\n\n"
    "=== t=1 ===\n"
    "buyer made an offer of $950.00\n\n"
    "=== t=2 ===\n"
    "seller rejected the offer of $950.00\n"
    "seller quit the negotiation\n"
  )


def test_wait_for_time_period_and_unknown_tools_still_read():
  simulator, buyer, seller = make_simulator()
  simulator.wait_for_time_period(buyer, 5)
  pop_all(simulator)
  simulator.all_events.append(Event(seller, 3, ToolType.SEARCH_PRICE, {"agent": seller, "query": "laptop"}))
  text = simulator.read_events()
  assert "=== t=0 ===\nbuyer waited for 5 time steps" in text
  assert "=== t=3 ===\nseller called search_price(query='laptop')" in text


def test_no_events_and_saving_to_a_file(tmp_path):
  simulator, _, _ = make_simulator()
  assert simulator.read_events() == "(no events)\n"

  simulator.make_offer(simulator.seller, 1400.0)
  pop_all(simulator)
  path = tmp_path / "logs" / "events.txt"
  text = simulator.read_events(filename=str(path))
  assert path.read_text() == text
  assert "seller made an offer of $1,400.00" in text
