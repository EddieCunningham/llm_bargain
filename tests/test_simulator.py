"""Tests for NegotiationSimulator in llm_bargain/engine.py.

Scripted agents stand in for the LLMs. Each one plays a fixed list of tool calls per turn, so a test
can drive a whole negotiation and check what the simulator recorded.
"""

import pytest

from llm_bargain.item import ListedItem
from llm_bargain import engine
from llm_bargain.agent import Agent
from llm_bargain.engine import (
  DealOutcome, Event, GameScenario, NegotiationSimulator, ToolType, ToolUsageError, event_batch_to_text
)

ITEM = ListedItem("Used Laptop", "desc", "feat", "https://example.invalid/x.jpg", 800.0, 1500.0)


class ScriptedAgent(Agent):
  """Plays turns[i] on its i-th turn. A turn is a list of (tool_name, kwargs) pairs."""

  def __init__(self, name, reservation_price, turns):
    self.agent_name = name
    self.reservation_price = reservation_price
    self.turns = list(turns)
    self.observations = []

  def take_turn(self, observation, tools):
    self.observations.append(observation)
    by_name = {tool.__name__: tool for tool in tools}
    calls = self.turns.pop(0) if self.turns else []
    for name, kwargs in calls:
      by_name[name](**kwargs)


def make_sim(buyer_turns=(), seller_turns=(), b=1200.0, s=900.0, max_rounds=10):
  buyer = ScriptedAgent("buyer", b, buyer_turns)
  seller = ScriptedAgent("seller", s, seller_turns)
  return NegotiationSimulator(buyer, seller, ITEM, max_rounds=max_rounds)


def test_game_scenario_follows_reservation_prices():
  assert make_sim(b=1200.0, s=900.0).get_game_scenario() == GameScenario.GFT
  assert make_sim(b=850.0, s=1100.0).get_game_scenario() == GameScenario.NGFT


def test_make_offer_accepts_integer_price():
  # A parsed tool call delivers "1400" as the int 1400.
  sim = make_sim()
  sim.make_offer(sim.seller, 1400)
  assert len(sim.event_queue) == 1


def test_make_offer_rejects_nonpositive_price_with_tool_usage_error():
  sim = make_sim()
  with pytest.raises(ToolUsageError) as info:
    sim.make_offer(sim.seller, -5.0)
  assert info.value.tool_type == ToolType.MAKE_OFFER


def test_one_turn_can_push_several_events_at_the_same_timestamp():
  sim = make_sim()
  sim.send_message(sim.seller, "It is in great shape.")
  sim.make_offer(sim.seller, 1400.0)
  sim.wait_for_response(sim.seller)
  batch = sim.pop_event_batch()
  assert [e.tool_type for e in batch] == [ToolType.SEND_MESSAGE, ToolType.MAKE_OFFER, ToolType.WAIT_FOR_RESPONSE]
  assert sim.event_queue == []


def test_pop_event_batch_on_an_empty_turn_returns_no_events():
  sim = make_sim()
  assert sim.pop_event_batch() == []


def test_respond_to_offer_tool_supplies_the_calling_agent():
  sim = make_sim()
  sim.offer_log.append(engine.Offer(sim.seller, 1400.0, 0))
  tools = {tool.__name__: tool for tool in sim.get_tools_for(sim.buyer)}
  tools["respond_to_offer"](response=False)
  (event,) = sim.pop_event_batch()
  assert event.acting_agent is sim.buyer


def test_respond_to_offer_without_a_pending_offer_is_a_tool_usage_error():
  sim = make_sim()
  with pytest.raises(ToolUsageError):
    sim.respond_to_offer(sim.buyer, True)


def test_accepting_your_own_offer_is_a_tool_usage_error():
  sim = make_sim()
  sim.offer_log.append(engine.Offer(sim.seller, 1400.0, 0))
  with pytest.raises(ToolUsageError):
    sim.respond_to_offer(sim.seller, True)


def test_an_offer_takes_only_one_response():
  sim = make_sim()
  sim.offer_log.append(engine.Offer(sim.seller, 1400.0, 0))
  sim.respond_to_offer(sim.buyer, False)
  with pytest.raises(ToolUsageError, match="already responded"):
    sim.respond_to_offer(sim.buyer, True)


def test_a_rejected_offer_cannot_be_accepted_on_a_later_turn():
  # The seller rejects the buyer's 1000, the buyer only sends a message, and the seller then tries to accept the 1000.
  sim = make_sim(
    seller_turns=[[("make_offer", {"price": 1400.0})], [("respond_to_offer", {"response": False})], [("respond_to_offer", {"response": True})]],
    buyer_turns=[[("make_offer", {"price": 1000.0})], [("send_message", {"content": "Are you sure?"})]],
  )
  with pytest.raises(ToolUsageError, match="already responded"):
    sim.run()


def test_a_new_offer_after_a_rejection_can_be_accepted():
  sim = make_sim(
    seller_turns=[[("make_offer", {"price": 1400.0})], [("respond_to_offer", {"response": False})], [("respond_to_offer", {"response": True})]],
    buyer_turns=[[("make_offer", {"price": 1000.0})], [("make_offer", {"price": 1100.0})]],
  )
  summary = sim.run()
  assert (summary.deal_outome, summary.deal_price) == (DealOutcome.DEAL, 1100.0)


def test_quit_negotiation_works_before_any_outcome():
  sim = make_sim()
  sim.quit_negotiation(sim.buyer)
  (event,) = sim.pop_event_batch()
  assert event.tool_type == ToolType.QUIT_NEGOTIATION


def test_run_closes_a_deal_at_the_accepted_price():
  # Table 10 of the paper: seller 1400, buyer 950, seller 1150, buyer 1050, seller accepts.
  seller_turns = [
    [("make_offer", {"price": 1400.0})],
    [("send_message", {"content": "I can offer a discount."}), ("make_offer", {"price": 1150.0})],
    [("respond_to_offer", {"response": True})],
  ]
  buyer_turns = [
    [("send_message", {"content": "Too high."}), ("make_offer", {"price": 950.0})],
    [("make_offer", {"price": 1050.0})],
  ]
  sim = make_sim(buyer_turns, seller_turns)
  summary = sim.run()

  assert summary.deal_outome == DealOutcome.DEAL
  assert summary.deal_price == 1050.0
  assert summary.seller_offers == [1400.0, 1150.0]
  assert summary.buyer_offers == [950.0, 1050.0]
  assert summary.game_scenario == GameScenario.GFT
  assert (summary.buyer_reservation_price, summary.seller_reservation_price) == (1200.0, 900.0)
  # The seller accepts on the fifth turn, as in round 5 of Table 10.
  assert summary.num_rounds == 5
  assert [o.timestamp for o in sim.offer_log] == [0, 1, 2, 3]
  # The buyer sees the seller's opening turn, and the seller sees the buyer's counter.
  assert sim.buyer.observations[0] == "The seller offered $1,400.00."
  assert sim.seller.observations[1] == 'The buyer said: "Too high."\nThe buyer offered $950.00.'


def test_run_ends_with_no_deal_when_an_agent_quits():
  sim = make_sim(buyer_turns=[[("quit_negotiation", {})]], seller_turns=[[("make_offer", {"price": 1300.0})]])
  summary = sim.run()
  assert summary.deal_outome == DealOutcome.NO_DEAL
  assert summary.deal_price is None
  assert summary.num_rounds == 2


def test_run_ends_with_no_deal_at_the_round_limit():
  sim = make_sim(max_rounds=2)
  summary = sim.run()
  assert summary.deal_outome == DealOutcome.NO_DEAL
  assert summary.num_rounds == 2


def test_simulator_keeps_no_outcome_attributes():
  sim = make_sim(buyer_turns=[[("quit_negotiation", {})]], seller_turns=[[("make_offer", {"price": 1300.0})]])
  sim.run()
  assert not hasattr(sim, "outcome")
  assert not hasattr(sim, "deal_price")


def text_of(*events):
  return event_batch_to_text(list(events))


def test_event_text_describes_each_public_action_from_the_counterparts_view():
  seller = ScriptedAgent("seller", 900.0, [])
  assert text_of(Event(seller, 0, ToolType.MAKE_OFFER, {"agent": seller, "price": 1400})) == "The seller offered $1,400.00."
  assert text_of(Event(seller, 0, ToolType.SEND_MESSAGE, {"agent": seller, "content": "Hi there."})) == 'The seller said: "Hi there."'
  accept = Event(seller, 4, ToolType.RESPOND_TO_OFFER, {"agent": seller, "response": True, "price": 1050.0})
  reject = Event(seller, 4, ToolType.RESPOND_TO_OFFER, {"agent": seller, "response": False, "price": 1050.0})
  assert text_of(accept) == "The seller accepted your offer of $1,050.00."
  assert text_of(reject) == "The seller rejected your offer of $1,050.00."
  assert text_of(Event(seller, 4, ToolType.QUIT_NEGOTIATION, {"agent": seller})) == "The seller left the negotiation."
  assert text_of(Event(seller, 4, ToolType.WAIT_FOR_TIME_PERIOD, {"agent": seller, "duration": 60})) == "The seller waited 60 seconds."


def test_event_text_keeps_the_order_of_the_turn_and_skips_private_actions():
  buyer = ScriptedAgent("buyer", 1200.0, [])
  events = [
    Event(buyer, 1, ToolType.SEARCH_PRICE, {"agent": buyer}),
    Event(buyer, 1, ToolType.SEND_MESSAGE, {"agent": buyer, "content": "Too high."}),
    Event(buyer, 1, ToolType.MAKE_OFFER, {"agent": buyer, "price": 950.0}),
    Event(buyer, 1, ToolType.WAIT_FOR_RESPONSE, {"agent": buyer}),
  ]
  assert event_batch_to_text(events) == 'The buyer said: "Too high."\nThe buyer offered $950.00.'


def test_event_text_for_a_turn_with_no_public_actions():
  buyer = ScriptedAgent("buyer", 1200.0, [])
  assert event_batch_to_text([]) == "The other party did nothing this turn."
  assert event_batch_to_text([Event(buyer, 1, ToolType.WAIT_FOR_RESPONSE, {"agent": buyer})]) == "The other party did nothing this turn."


########################################################################################################
# Ending the negotiation


def opened_by_seller(price=1400.0):
  """A simulator where the seller has posted an offer and the buyer is to move."""
  sim = make_sim()
  sim.make_offer(sim.seller, price)
  sim.extract_simulation_events(sim.pop_event_batch())
  sim.clock = 1
  return sim


def test_a_wait_after_accepting_keeps_the_deal_price():
  sim = make_sim(
    seller_turns=[[("make_offer", {"price": 1400.0})], [("make_offer", {"price": 1300.0})]],
    buyer_turns=[[("respond_to_offer", {"response": True}), ("wait_for_time_period", {"duration": 1})], []],
  )
  summary = sim.run()
  assert summary.deal_outome == DealOutcome.DEAL
  assert summary.deal_price == 1400.0
  assert summary.num_rounds == 2
  assert summary.seller_offers == [1400.0]


def test_no_offer_or_response_after_accepting():
  sim = opened_by_seller()
  sim.respond_to_offer(sim.buyer, True)
  with pytest.raises(ToolUsageError, match="The negotiation has ended"):
    sim.make_offer(sim.buyer, 1000.0)
  with pytest.raises(ToolUsageError, match="The negotiation has ended"):
    sim.respond_to_offer(sim.buyer, True)
  with pytest.raises(ToolUsageError, match="The negotiation has ended"):
    sim.quit_negotiation(sim.buyer)


def test_no_offer_or_accept_after_quitting_but_messages_still_send():
  sim = opened_by_seller()
  sim.quit_negotiation(sim.buyer)
  with pytest.raises(ToolUsageError, match="The negotiation has ended"):
    sim.respond_to_offer(sim.buyer, True)
  with pytest.raises(ToolUsageError, match="The negotiation has ended"):
    sim.make_offer(sim.buyer, 1000.0)
  sim.send_message(sim.buyer, "Too expensive for me, sorry.")
  modifiers, _ = sim.extract_simulation_events(sim.pop_event_batch())
  agent_quit, agent_accepted, deal_price, _ = modifiers
  assert (agent_quit, agent_accepted, deal_price) == (True, False, None)


########################################################################################################
# Running several negotiations at once


def test_run_simulations_returns_each_summary_in_order():
  sims = [
    make_sim(seller_turns=[[("make_offer", {"price": 1400.0})]], buyer_turns=[[("respond_to_offer", {"response": True})]]),
    make_sim(seller_turns=[[("make_offer", {"price": 1300.0})]], buyer_turns=[[("quit_negotiation", {})]]),
  ]
  summaries = engine.run_simulations(sims)
  assert [s.deal_outome for s in summaries] == [DealOutcome.DEAL, DealOutcome.NO_DEAL]
  assert [s.seller_offers for s in summaries] == [[1400.0], [1300.0]]
  assert summaries[0].deal_price == 1400.0


def test_run_simulations_plays_the_negotiations_at_the_same_time():
  import threading

  # Every seller waits on its first turn until all of them have started one. Played one after
  # another, the first seller would wait alone and the barrier would time out.
  barrier = threading.Barrier(3, timeout=5)

  class WaitingSeller(ScriptedAgent):
    def take_turn(self, observation, tools):
      barrier.wait()
      super().take_turn(observation, tools)

  sims = []
  for _ in range(3):
    sim = make_sim(seller_turns=[[("quit_negotiation", {})]])
    sim.seller.__class__ = WaitingSeller
    sims.append(sim)
  summaries = engine.run_simulations(sims)
  assert [s.deal_outome for s in summaries] == [DealOutcome.NO_DEAL] * 3


def test_run_simulations_rejects_an_agent_shared_by_two_negotiations():
  sim = make_sim()
  other = NegotiationSimulator(ScriptedAgent("buyer", 1200.0, []), sim.seller, ITEM)
  with pytest.raises(ValueError):
    engine.run_simulations([sim, other])


def test_run_simulations_with_no_negotiations():
  assert engine.run_simulations([]) == []
