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
  QUIT_NEGOTIATION = "quit_negotiation"
  WAIT_FOR_RESPONSE = "wait_for_response"

class ToolUsageError(Exception):
  def __init__(self, message, tool_type: ToolType | None, data: Any):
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
    elif event.tool_type == ToolType.WAIT_FOR_RESPONSE:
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

  deal_price: float | None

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
    use_status_text: bool=True,
  ):
    self.buyer = buyer
    self.seller = seller
    self.item = item

    self.max_rounds = max_rounds
    # Whether each observation closes with the status line that status_text builds.
    self.use_status_text = use_status_text
    self.clock = 0
    self.event_queue: List[Tuple[int, int, Event]] = []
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

  def respond_to_offer(self, agent: Agent, response: bool, price: float | None = None) -> str:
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
        "There is no offer from the other party to respond to.  Prices mentioned in messages are not formal offers.",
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

    _is_close = lambda a, b: abs(a - b) >= 0.005
    if response and price is not None and _is_close(price, offer.price):
      raise ToolUsageError(
        f"The open offer is ${offer.price:,.2f}, not ${price:,.2f}.  Accepting closes the deal at ${offer.price:,.2f}.  Prices mentioned in messages are not formal offers.",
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

  def get_tools_for(self, agent: Agent):
    def make_offer(price: float):
      """
      Propose a binding price for the item.  The other party can accept or reject it.

      Args:
        price: The offered price in dollars.
      """
      return self.make_offer(agent, price)

    def respond_to_offer(response: bool, price: float):
      """
      Accept or reject the offer.

      Args:
        response: True if accepting offer, False if rejecting
        price: The price of the offer you are answering, must match actual open offer price.
      """
      return self.respond_to_offer(agent, response, price)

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

    return [
      make_offer,
      respond_to_offer,
      send_message,
      wait_for_response,
      quit_negotiation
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

      elif event.tool_type == ToolType.QUIT_NEGOTIATION:
        agent_quit = True

      elif event.tool_type == ToolType.WAIT_FOR_RESPONSE:
        pass

      else:
        filtered_events.append(event)

    return (agent_quit, agent_accepted, deal_price), filtered_events

  def status_text(self, agent: Agent) -> str:
    """
    Describe where the negotiation stands for the agent about to play.  The text gives the turn number,
    counted over both agents' turns, and says which offer is open.  An observation by itself holds only
    the other party's last actions, so after an empty turn it does not say whose offer is waiting.
    The line closes every observation when use_status_text is set.
    """
    other = "buyer" if self.get_agent_name(agent) == "seller" else "seller"

    offer = self.offer_log[-1] if len(self.offer_log) > 0 else None
    if offer is None:
      offers = "No offer has been made yet. A price is binding only when it is made with make_offer."
    elif offer.agent is agent and offer is self.answered_offer:
      offers = f"The {other} rejected your offer of ${offer.price:,.2f}. No offer is open, so the next price needs a make_offer."
    elif offer.agent is agent:
      offers = f"Your offer of ${offer.price:,.2f} is open for the {other} to answer. No offer from the {other} is open, so respond_to_offer has nothing to answer."
    elif offer is self.answered_offer:
      offers = f"You rejected the {other}'s offer of ${offer.price:,.2f}. No offer is open, so the next price needs a make_offer."
    else:
      offers = f"The {other}'s offer of ${offer.price:,.2f} is open. respond_to_offer accepts or rejects it at that price."

    return f"[Turn {self.clock + 1}. {offers}]"

  def run(self):

    agent = self.seller
    observation = "The negotiation is starting and you move first. Post your opening price with make_offer and tell the buyer about the item with send_message."
    outcome = DealOutcome.NO_DEAL
    deal_price = None

    # If any agent accepts or quits, stop after its turn is over.
    __stop_game_on_next_turn = False

    while self.clock < self.max_rounds or (
      self.clock == self.max_rounds
      and len(self.offer_log) > 0
      and self.offer_log[-1].timestamp == self.max_rounds - 1
      and self.offer_log[-1].agent is not agent
    ):

      # Add on the status text
      if self.use_status_text:
        observation = observation + "\n" + self.status_text(agent)

      # Agent uses the tools
      agent.take_turn(observation, self.get_tools_for(agent))

      # Get the next events to process
      event_batch = self.pop_event_batch()

      # Look for events that affect the control flow of the negotiation
      modifiers, event_batch = self.extract_simulation_events(event_batch)
      agent_quit, agent_accepted, deal_price = modifiers
      agent_quit: bool
      agent_accepted: bool

      # The clock advances as soon as the turn's events are processed, so it equals the number of turns played.
      self.clock += 1

      if agent_quit:
        outcome = DealOutcome.NO_DEAL
        __stop_game_on_next_turn = True

      if agent_accepted:
        outcome = DealOutcome.DEAL
        __stop_game_on_next_turn = True

      # Turn the events to natural language
      observation: str = event_batch_to_text(event_batch)

      if __stop_game_on_next_turn:
        break

      # Swap turns
      agent = self.seller if agent == self.buyer else self.buyer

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
