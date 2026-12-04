import numpy as np
from typing import Any, List, Tuple
from pathlib import Path
from llm_bargain.model import AbstractChatModel

######################################################################

class Agent:

  def __init__(
    self,
    agent_name: str,
    reservation_price: float,
    is_seller: bool,
    model: AbstractChatModel,
    system_prompt: str,
    max_tool_calls: int = 3,
    max_generation_per_turn: int = 5,
    seed: int | None = None,
  ):
    self.agent_name = agent_name
    self.reservation_price = reservation_price
    self.is_seller = is_seller

    self.model = model
    self.max_tool_calls = max_tool_calls
    self.max_generation_per_turn = max_generation_per_turn

    # The agent's own view of the negotiation, in chat-template messages.
    self.messages: list[dict] = [{"role": "system", "content": system_prompt}]

    self.tool_errors = []

    self.rng = np.random.default_rng(seed) if seed is not None else None

  def read_messages(self, filename: str | None = None) -> str:
    """
    Format the message list as plain text, one block per message, and optionally save it.
    Each tool result is labeled with the name of the call it answers, matched by order.
    """
    blocks = []
    pending_call_names = []
    for message in self.messages:
      role = message["role"]

      if role == "assistant":
        lines = []
        if message.get("reasoning_content"):
          lines += ["[thinking]", message["reasoning_content"].strip()]
        if message.get("content"):
          lines += ["[reply]", message["content"].strip()]
        pending_call_names = []
        for tool_call in message.get("tool_calls") or []:
          name = tool_call["function"]["name"]
          arguments = tool_call["function"]["arguments"]
          if isinstance(arguments, dict):
            arguments = ", ".join(f"{key}={value!r}" for key, value in arguments.items())
          lines.append(f"[tool call] {name}({arguments})")
          pending_call_names.append(name)
        header = f"=== ASSISTANT ({self.agent_name}) ==="
        body = "\n".join(lines) if lines else "(empty)"

      elif role == "tool":
        name = pending_call_names.pop(0) if pending_call_names else "unknown call"
        header = f"=== TOOL RESULT ({name}) ==="
        body = str(message.get("content"))

      else:
        header = f"=== {role.upper()} ==="
        body = str(message.get("content", ""))

      blocks.append(f"{header}\n{body}")

    text = "\n\n".join(blocks) + "\n"
    if filename is not None:
      path = Path(filename)
      path.parent.mkdir(parents=True, exist_ok=True)
      path.write_text(text)
    return text

  def take_turn(self, observation: str, tools: List) -> None:
    """
    Play one turn of the negotiation in response to the counterpart's latest actions.
    """
    from llm_bargain.engine import ToolUsageError

    self.messages.append({"role": "user", "content": observation})

    model: AbstractChatModel = self.model

    # If the agent uses a tool incorrectly, we'll iterate
    tool_usage_error = True # Default to true to enter while loop
    num_generations = 0
    n_tool_calls = 0

    turn_over = False
    while (tool_usage_error or not turn_over) and num_generations < self.max_generation_per_turn and n_tool_calls < self.max_tool_calls:
      num_generations += 1

      # Apply the chat template to get the string the model consumes
      context = model.apply_chat_template(self.messages, tools)

      # Generate a response
      seed = int(self.rng.integers(2**31)) if self.rng is not None else None
      response = model.generate_from_context(context, seed=seed)

      # Extract the tool calls.  parse_response looks through prefix=context for the start
      # of this current turn, then prepends response with it, and then parses both using
      # the template to construct the new messages.  tools contains the information about
      # the types that the tool expects, so it lets parse_response cast them correctly.
      reply_message = model.parse_response(context, response, tools)

      # Execute each of the tool calls.
      name_to_tool = {tool.__name__: tool for tool in tools}
      tool_calls = reply_message.get("tool_calls", [])
      tool_usage_error = False
      tool_messages = []
      for tc in tool_calls:

        name = tc["function"]["name"]
        kwargs = tc["function"]["arguments"]

        if n_tool_calls >= self.max_tool_calls and name != "wait_for_response":
          tool_messages.append({"role": "tool", "content": f"Tool usage error: This call was not run.  A turn allows {self.max_tool_calls} tool calls besides wait_for_response."})
          continue

        try:
          if name not in name_to_tool:
            raise ToolUsageError(f"There is no tool named {name}", None, kwargs)

          # Actually call the tool itself
          tool_output = name_to_tool[name](**kwargs)

          # Mark the end of the turn
          if name in ("wait_for_response", "quit_negotiation") or (name == "respond_to_offer" and kwargs.get("response") is True):
            turn_over = True

        except (ToolUsageError, TypeError) as e:
          tool_output = f"Tool usage error: {e}".replace(getattr(name_to_tool.get(name), "__qualname__", name), name)
          self.tool_errors.append(e)
          tool_usage_error = True

        # Keep looping over the other tool calls when we hit a tool error so that
        # the tools that are valid modify the negotiation state if needed, and the
        # agent only needs to regenerate the invalid tool call.

        tool_messages.append({"role": "tool", "content": tool_output})

        # Wait for response doesn't take a turn
        if name != "wait_for_response":
          n_tool_calls += 1

      # In case we don't run all of the tool calls, only keep the ones that were run
      if len(tool_calls) > 0:
        reply_message["tool_calls"] = tool_calls[:len(tool_messages)]

      # When the agent doesn't call a tool, tell it to end its turn.  This counts as a tool error.
      if len(tool_calls) == 0 and not turn_over:
        self.tool_errors.append(ToolUsageError("The reply called no tool", None, {}))
        tool_usage_error = True
        tool_messages.append({
                                "role": "user",
                                "content": "Your reply called no tool, so the other party saw nothing. Call wait_for_response to end your turn."
                              }
                            )

      # Concat the new messages to the message list.  The loop generates again after a tool usage error and while the turn is not over.
      self.messages = self.messages + [reply_message] + tool_messages
