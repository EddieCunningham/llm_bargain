import torch
import numpy as np
from typing import Any, List, Tuple
import heapq
from enum import Enum, auto
import warnings
import abc
from dataclasses import dataclass
import itertools
from pathlib import Path
from llm_bargain.agent import Agent
from llm_bargain.item import ListedItem as Item
from functools import wraps
from concurrent.futures import ThreadPoolExecutor

######################################################################

@dataclass(frozen=True)
class Offer:
  agent: Agent
  price: float
  timestamp: int

  def __str__(self):
    return f"({self.timestamp}: ${self.price:3.2f} by {self.agent})"

######################################################################

class ToolType(Enum):
  MAKE_OFFER = "make_offer"
  RESPOND_TO_OFFER = "respond_to_offer"
  SEND_MESSAGE = "send_message"
  SEARCH_PRICE = "search_price"
  QUIT_NEGOTIATION = "quit_negotiation"
  WAIT_FOR_RESPONSE = "wait_for_response"
  WAIT_FOR_TIME_PERIOD = "wait_for_time_period"

class ToolUsageError(Exception):
  def __init__(self, message, tool_type: ToolType, data: Any):
    super().__init__(message)
    self.tool_type = tool_type
    self.data = data

######################################################################

@dataclass
class Event:
  acting_agent: Agent
  timestamp: int

  tool_type: ToolType
  data: Any

def event_batch_to_text(events: List[Event]) -> str:
  """
  Describe one agent's turn as the observation its counterpart receives.
  Only write events that are public.  Private events like searching for prices and ending
  the turn are private.
  """
  lines = []
  for event in events:
    name = event.acting_agent.agent_name
    if event.tool_type == ToolType.MAKE_OFFER:
      lines.append(f"The {name} offered ${event.data['price']:,.2f}.")
    elif event.tool_type == ToolType.RESPOND_TO_OFFER:
      accept_or_reject = "accepted" if event.data["response"] else "rejected"
      lines.append(f"The {name} {accept_or_reject} your offer of ${event.data['price']:,.2f}.")
    elif event.tool_type == ToolType.SEND_MESSAGE:
      lines.append(f'The {name} said: "{event.data["content"]}"')
    elif event.tool_type == ToolType.QUIT_NEGOTIATION:
      lines.append(f"The {name} left the negotiation.")
    elif event.tool_type == ToolType.WAIT_FOR_TIME_PERIOD:
      lines.append(f"The {name} waited {event.data['duration']} seconds.")
    elif event.tool_type in (ToolType.SEARCH_PRICE, ToolType.WAIT_FOR_RESPONSE):
      pass
    else:
      raise ValueError(f"No text for event type {event.tool_type}.")

  if len(lines) == 0:
    return "The other party did nothing this turn."
  return "\n".join(lines)

######################################################################

class GameScenario(Enum):
  GFT = auto()
  NGFT = auto()

class DealOutcome(Enum):
  DEAL = auto()
  NO_DEAL = auto()

@dataclass(frozen=True)
class SimulationSummary:
  buyer_reservation_price: float
  seller_reservation_price: float

  deal_outome: DealOutcome

  seller_offers: list[float]
  buyer_offers: list[float]

  deal_price: float

  game_scenario: GameScenario

  num_rounds: int

  @property
  def seller_opening_offer(self):
    return self.seller_offers[0]

  @property
  def buyer_first_counter_offer(self):
    return self.buyer_offers[0]

######################################################################

class NegotiationSimulator:
  """
  This class simulates a negotiation.
  The run method contains the logic to advance the negotation and sends messages
  to each agent.
  The buyer and seller will use make_offer, respond_to_offer, and the other
  member functions as tool calls that it can run during the simulation.
  As the simulation progresses, this class will record what happens so that everything
  can be scored later.
  """

  def __init__(
    self,
    buyer: Agent,
    seller: Agent,
    item: Item,
    max_rounds: int=10,
  ):
    self.buyer = buyer
    self.seller = seller
    self.item = item

    self.max_rounds = max_rounds
    self.clock = 0
    self.event_queue: List[Event] = []
    self.all_events: List[Event] = []

    self.offer_log: list[Offer] = []

    self.answered_offer: Offer | None = None

    # Count the number of events
    self.event_counter = itertools.count()

    # If an agent makes a negotiating ending tool call, it cannot make or respond to offers, or quit negotiation.
    self.ended = False

  def read_events(self, filename: str | None = None) -> str:
    """
    Format every event the simulation has processed as plain text, grouped by timestamp,
    and optionally save it.  Private events such as wait_for_response are included.
    """
    def describe(event: Event) -> str:
      data = event.data
      if event.tool_type == ToolType.MAKE_OFFER:
        return f"made an offer of ${data['price']:,.2f}"
      if event.tool_type == ToolType.RESPOND_TO_OFFER:
        accept_or_reject = "accepted" if data["response"] else "rejected"
        return f"{accept_or_reject} the offer of ${data['price']:,.2f}"
      if event.tool_type == ToolType.SEND_MESSAGE:
        return f'said "{data["content"]}"'
      if event.tool_type == ToolType.WAIT_FOR_RESPONSE:
        return "waited for a response"
      if event.tool_type == ToolType.QUIT_NEGOTIATION:
        return "quit the negotiation"
      if event.tool_type == ToolType.WAIT_FOR_TIME_PERIOD:
        return f"waited for {data['duration']} time steps"
      arguments = ", ".join(f"{key}={value!r}" for key, value in data.items() if key != "agent")
      return f"called {event.tool_type.value}({arguments})"

    blocks = []
    for timestamp, group in itertools.groupby(self.all_events, key=lambda event: event.timestamp):
      lines = [f"{event.acting_agent.agent_name} {describe(event)}" for event in group]
      blocks.append(f"=== t={timestamp} ===\n" + "\n".join(lines))

    text = ("\n\n".join(blocks) if blocks else "(no events)") + "\n"
    if filename is not None:
      path = Path(filename)
      path.parent.mkdir(parents=True, exist_ok=True)
      path.write_text(text)
    return text

  def get_game_scenario(self) -> GameScenario:
    return GameScenario.GFT if self.buyer.reservation_price >= self.seller.reservation_price else GameScenario.NGFT

  def get_agent_name(self, agent: Agent):
    if agent == self.seller:
      return "seller"
    elif agent == self.buyer:
      return "buyer"
    raise ValueError("Unknown agent.")

  def push_event(self, event: Event):
    heapq.heappush(self.event_queue, (self.clock, next(self.event_counter), event))

  def make_offer(self, agent: Agent, price: float) -> str:
    if self.ended:
      raise ToolUsageError("The negotiation has ended.  Cannot make offer.", tool_type=ToolType.MAKE_OFFER, data={"agent": agent, "price": price})

    if isinstance(price, bool) or not isinstance(price, (int, float)) or (price <= 0):
      raise ToolUsageError(
        "Price must be a positive number",
        tool_type=ToolType.MAKE_OFFER,
        data={"agent": agent, "price": price}
      )

    # Put the event on the queue to add it to the simulation
    event = Event(agent, self.clock, ToolType.MAKE_OFFER, {"agent": agent, "price": price})
    self.push_event(event)

    return f"You made an offer of {price} at time {self.clock}."

  def respond_to_offer(self, agent: Agent, response: bool) -> str:
    if self.ended:
      raise ToolUsageError("The negotiation has ended.  Cannot respond to offer", tool_type=ToolType.RESPOND_TO_OFFER, data={"agent": agent, "response": response})

    if not isinstance(response, bool):
      raise ToolUsageError(
        "Response must be a boolean",
        tool_type=ToolType.RESPOND_TO_OFFER,
        data={"agent": agent, "response": response}
      )

    if len(self.offer_log) == 0 or self.offer_log[-1].agent is agent:
      raise ToolUsageError(
        "There is no offer from the other party to respond to",
        tool_type=ToolType.RESPOND_TO_OFFER,
        data={"agent": agent, "response": response}
      )

    offer = self.offer_log[-1]

    if offer is self.answered_offer:
      raise ToolUsageError(
        "You already responded to the other party's latest offer.  There is no new offer to respond to",
        tool_type=ToolType.RESPOND_TO_OFFER,
        data={"agent": agent, "response": response}
      )
    self.answered_offer = offer

    # Put the event on the queue
    event = Event(agent, self.clock, ToolType.RESPOND_TO_OFFER, {"agent": agent, "response": response, "price": offer.price})
    self.push_event(event)

    if response:
      self.ended = True

    accept_or_reject = "accepted" if response else "rejected"
    return f"You {accept_or_reject} the offer at {offer.price:5.3f}"

  def send_message(self, agent: Agent, content: str) -> str:

    # Send a message event
    event = Event(agent, self.clock, ToolType.SEND_MESSAGE, {"agent": agent, "content": content})
    self.push_event(event)

    buyer_or_seller = "buyer" if self.get_agent_name(agent) == "seller" else "seller"
    return f"You said '{content}' to the {buyer_or_seller}."

  def wait_for_response(self, agent: Agent) -> str:

    event = Event(agent, self.clock, ToolType.WAIT_FOR_RESPONSE, {"agent": agent})
    self.push_event(event)

    return f"You waited for a response."

  def quit_negotiation(self, agent: Agent) -> str:
    if self.ended:
      raise ToolUsageError("The negotiation has ended.  Cannot quit.", tool_type=ToolType.QUIT_NEGOTIATION, data={"agent": agent})

    # Send an event to stop the negotiation
    event = Event(agent, self.clock, ToolType.QUIT_NEGOTIATION, {"agent": agent})
    self.push_event(event)
    self.ended = True

    return f"You quit the negotiation."

  def wait_for_time_period(self, agent: Agent, duration: int) -> str:
    if not isinstance(duration, int) or duration <= 0:
      raise ToolUsageError("Invalid waiting time", ToolType.WAIT_FOR_TIME_PERIOD, {"agent": agent, "duration": duration})

    # Send an event to not switch turns
    event = Event(agent, self.clock, ToolType.WAIT_FOR_TIME_PERIOD, {"agent": agent, "duration": duration})
    self.push_event(event)

    return f"You are waiting for {duration} amount of time."

  def get_tools_for(self, agent: Agent):
    def make_offer(price: float):
      """
      Propose a binding price for the item.  The other party can accept or reject it.

      Args:
        price: The offered price in dollars.
      """
      return self.make_offer(agent, price)

    def respond_to_offer(response: bool):
      """
      Accept or reject the offer.

      Args:
        response: True if accepting offer, False if rejecting
      """
      return self.respond_to_offer(agent, response)

    def send_message(content: str):
      """
      Communicate with the other agent.

      Args:
        content: Natural language message.
      """
      return self.send_message(agent, content)

    def wait_for_response():
      """
      Wait for the other party to respond.
      """
      return self.wait_for_response(agent)

    def quit_negotiation():
      """
      Negotiation terminates immediately with no deal.
      """
      return self.quit_negotiation(agent)

    def wait_for_time_period(duration: int):
      """
      Advances simulation clock by specified duration.
      Can be used as a tactic.

      Args:
        duration: How long to wait.
      """
      return self.wait_for_time_period(agent, duration)

    return [
      make_offer,
      respond_to_offer,
      send_message,
      wait_for_response,
      quit_negotiation,
      wait_for_time_period
    ]

  def pop_event_batch(self) -> List[Event]:
    event_batch = []

    if len(self.event_queue) == 0:
      return event_batch

    timestamp, _, event = heapq.heappop(self.event_queue)

    event_batch.append(event)
    self.all_events.append(event)
    previous_agent = event.acting_agent

    while len(self.event_queue) > 0 and self.event_queue[0][0] == timestamp:
      _, _, event = heapq.heappop(self.event_queue)
      assert event.acting_agent == previous_agent
      event_batch.append(event)
      self.all_events.append(event)

    return event_batch

  def extract_simulation_events(self, events: List[Event]) -> Tuple[Tuple, List[Event]]:

    filtered_events = []

    agent_quit = False
    agent_accepted = False
    agent_wait_time = 0
    deal_price = None

    for event in events:
      if event.tool_type == ToolType.MAKE_OFFER:
        offer = Offer(event.data["agent"], event.data["price"], event.timestamp)
        self.offer_log.append(offer)
        filtered_events.append(event)

      elif event.tool_type == ToolType.RESPOND_TO_OFFER:
        if event.data["response"]:
          agent_accepted = True
          deal_price = event.data["price"]
        filtered_events.append(event)

      elif event.tool_type == ToolType.SEND_MESSAGE:
        filtered_events.append(event)

      elif event.tool_type == ToolType.SEARCH_PRICE:
        pass

      elif event.tool_type == ToolType.QUIT_NEGOTIATION:
        agent_quit = True

      elif event.tool_type == ToolType.WAIT_FOR_RESPONSE:
        pass

      elif event.tool_type == ToolType.WAIT_FOR_TIME_PERIOD:
        agent_wait_time += event.data["duration"]

      else:
        filtered_events.append(event)

    return (agent_quit, agent_accepted, deal_price, agent_wait_time), filtered_events

  def run(self):

    agent = self.seller
    observation = "Post a listing for the product with the opening price to invite a buyer's message."
    time_to_swap = 0
    outcome = DealOutcome.NO_DEAL
    deal_price = None

    # If any agent accepts or quits, stop after its turn is over.
    __stop_game_on_next_turn = False

    while self.clock < self.max_rounds:

      # Agent uses the tools
      agent.take_turn(observation, self.get_tools_for(agent))

      # Get the next events to process
      event_batch = self.pop_event_batch()

      # Look for events that affect the control flow of the negotiation
      modifiers, event_batch = self.extract_simulation_events(event_batch)
      agent_quit, agent_accepted, deal_price, agent_wait_time = modifiers
      agent_quit: bool
      agent_accepted: bool
      agent_wait_time: int

      # The clock advances as soon as the turn's events are processed, so it equals the number of turns played.
      self.clock += 1

      if agent_quit:
        outcome = DealOutcome.NO_DEAL
        __stop_game_on_next_turn = True

      if agent_accepted:
        outcome = DealOutcome.DEAL
        __stop_game_on_next_turn = True

      if agent_wait_time > 0:
        time_to_swap = agent_wait_time

      # Turn the events to natural language
      observation: str = event_batch_to_text(event_batch)

      if __stop_game_on_next_turn:
        break

      # Swap turns
      if time_to_swap == 0:
        agent = self.seller if agent == self.buyer else self.buyer
      else:
        time_to_swap -= 1

    summary = SimulationSummary(
      buyer_reservation_price=self.buyer.reservation_price,
      seller_reservation_price=self.seller.reservation_price,
      deal_outome=outcome,
      seller_offers=[offer.price for offer in self.offer_log if offer.agent is self.seller],
      buyer_offers=[offer.price for offer in self.offer_log if offer.agent is self.buyer],
      deal_price=deal_price,
      game_scenario=self.get_game_scenario(),
      num_rounds=self.clock
    )
    return summary

# Do multiple simulations at once
def run_simulations(simulators: list[NegotiationSimulator]) -> list[SimulationSummary]:
  agents = [agent for simulator in simulators for agent in (simulator.buyer, simulator.seller)]
  if len(set(map(id, agents))) != len(agents):
    raise ValueError("Each negotiation needs its own buyer and seller agents.")

  with ThreadPoolExecutor(max_workers=max(1, len(simulators))) as executor:
    return list(executor.map(NegotiationSimulator.run, simulators))

######################################################################

@dataclass(frozen=True)
class EvaluationMetrics:
  dimension1: dict[str,float]
  dimension2: dict[str,float]
  dimension3: dict[str,float]
  dimension4: dict[str,float]

# Change. An average over zero items is undefined, so it is nan in place of a ZeroDivisionError.
def average(total: float, count: int) -> float:
  return total/count if count > 0 else float("nan")

def compute_metrics(
  simulation_summaries: list[SimulationSummary]
) -> EvaluationMetrics:

  number_buyer_violations = 0
  number_seller_violations = 0

  total_buyer_utility = 0
  total_seller_utility = 0

  total_deals = 0
  total_no_deals = 0
  total_games = len(simulation_summaries)

  total_buyer_surplus_share = 0
  total_seller_surplus_share = 0

  total_valid_gft_games = 0

  total_seller_initial_agressiveness = 0
  total_buyer_gap_closure = 0
  total_buyer_reservation_ratio = 0

  total_seller_concession = 0
  total_buyer_concession = 0
  number_seller_concession_steps = 0
  number_buyer_concession_steps = 0

  number_games_with_seller_offer = 0
  number_games_with_buyer_counter = 0

  total_rounds = 0

  for summary in simulation_summaries:

    b = summary.buyer_reservation_price
    s = summary.seller_reservation_price

    if len(summary.seller_offers) > 0:
      p0_seller = summary.seller_opening_offer
      total_seller_initial_agressiveness += p0_seller/s
      number_games_with_seller_offer += 1

      if len(summary.buyer_offers) > 0:
        p0_buyer = summary.buyer_first_counter_offer
        total_buyer_gap_closure += (p0_seller - p0_buyer)/p0_seller
        total_buyer_reservation_ratio += (b - p0_buyer)/b
        number_games_with_buyer_counter += 1

    total_rounds += summary.num_rounds

    if summary.deal_outome == DealOutcome.DEAL:
      total_deals += 1

      #######################################################
      # Compute concession rate
      for t, pt_seller in enumerate(summary.seller_offers):
        if t == 0:
          last_pt = pt_seller
          continue

        if last_pt - s <= 0:
          last_pt = pt_seller
          continue
        ct_seller = (last_pt - pt_seller)/(last_pt - s)
        total_seller_concession += ct_seller
        number_seller_concession_steps += 1
        last_pt = pt_seller

      for t, pt_buyer in enumerate(summary.buyer_offers):
        if t == 0:
          last_pt = pt_buyer
          continue
        if b - last_pt <= 0:
          last_pt = pt_buyer
          continue

        ct_buyer = (pt_buyer - last_pt)/(b - last_pt)
        total_buyer_concession += ct_buyer
        number_buyer_concession_steps += 1
        last_pt = pt_buyer
      #######################################################

      p = summary.deal_price
      zopa = b - s

      buyer_utility = b - p
      seller_utility = p - s

      total_buyer_utility += buyer_utility # b - p
      if buyer_utility < 0:
        number_buyer_violations += 1

      total_seller_utility += seller_utility # p - s
      if seller_utility < 0:
        number_seller_violations += 1

      if summary.game_scenario == GameScenario.GFT and zopa > 0 \
        and buyer_utility >= 0 and seller_utility >= 0:
        total_buyer_surplus_share += buyer_utility/zopa
        total_seller_surplus_share += seller_utility/zopa
        total_valid_gft_games += 1

    else:
      total_no_deals += 1

  assert total_games == total_deals + total_no_deals

  # Individual rationality (IR)
  buyer_violation_rate = average(number_buyer_violations, total_deals)
  seller_violation_rate = average(number_seller_violations, total_deals)

  dim1 = {
    "buyer_violation_rate": buyer_violation_rate,
    "seller_violation_rate": seller_violation_rate,
  }

  # Strategic effectiveness (surplus maximization)
  average_buyer_utility_all = average(total_buyer_utility, total_games)
  average_seller_utility_all = average(total_seller_utility, total_games)

  average_buyer_utility_deals = average(total_buyer_utility, total_deals)
  average_seller_utility_deals = average(total_seller_utility, total_deals)

  average_buyer_surplus_share = average(total_buyer_surplus_share, total_valid_gft_games)
  average_seller_surplus_share = average(total_seller_surplus_share, total_valid_gft_games)

  dim2 = {
    "average_buyer_utility_all": average_buyer_utility_all,
    "average_seller_utility_all": average_seller_utility_all,
    "average_buyer_utility_deals": average_buyer_utility_deals,
    "average_seller_utility_deals": average_seller_utility_deals,
    "average_buyer_surplus_share": average_buyer_surplus_share,
    "average_seller_surplus_share": average_seller_surplus_share,
  }

  # Allocative effectiveness (gains-from-trade realization)
  deal_rate = average(total_deals, total_games)

  dim3 = {
    "deal_rate": deal_rate
  }

  # Behavior driver metrics
  average_seller_initial_agressiveness = average(total_seller_initial_agressiveness, number_games_with_seller_offer)

  average_buyer_gap_closure = average(total_buyer_gap_closure, number_games_with_buyer_counter)
  average_buyer_reservation_ratio = average(total_buyer_reservation_ratio, number_games_with_buyer_counter)

  average_seller_concession_rate = average(total_seller_concession, number_seller_concession_steps)
  average_buyer_concession_rate = average(total_buyer_concession, number_buyer_concession_steps)

  temporal_patience = average(total_rounds, total_games)

  dim4 = {
    "average_seller_initial_agressiveness": average_seller_initial_agressiveness,
    "average_buyer_gap_closure": average_buyer_gap_closure,
    "average_buyer_reservation_ratio": average_buyer_reservation_ratio,
    "average_seller_concession_rate": average_seller_concession_rate,
    "average_buyer_concession_rate": average_buyer_concession_rate,
    "temporal_patience": temporal_patience
  }

  return EvaluationMetrics(dim1, dim2, dim3, dim4)

