import torch
import numpy as np
from typing import Any, List, Tuple
import heapq
from enum import Enum, auto
import warnings
import abc
from dataclasses import dataclass
import inspect
import re
from pathlib import Path
from transformers.utils import get_json_schema
from transformers import Qwen3_5Tokenizer, Qwen3_5ForCausalLM
import optree

######################################################################

class Agent:

  def __init__(
    self,
    agent_name: str,
    reservation_price: float,
    is_seller: bool,
    tokenizer: Qwen3_5Tokenizer,
    model,
    system_prompt: str,
    max_tool_calls: int = 3,
    max_generation_per_turn: int = 2,
    max_new_tokens: int = 4096,
    enable_thinking: bool = False,
  ):
    self.agent_name = agent_name
    self.reservation_price = reservation_price
    self.is_seller = is_seller

    self.tokenizer = tokenizer
    self.model = model
    self.max_tool_calls = max_tool_calls
    self.max_generation_per_turn = max_generation_per_turn
    self.max_new_tokens = max_new_tokens
    self.enable_thinking = enable_thinking

    # The agent's own view of the negotiation, in chat-template messages.
    self.messages: list[dict] = [{"role": "system", "content": system_prompt}]

    self.tool_errors = []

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

    model: Qwen3_5ForCausalLM = self.model
    tokenizer: Qwen3_5Tokenizer = self.tokenizer

    # If the agent uses a tool incorrectly, we'll iterate
    tool_usage_error = True # Default to true to enter while loop
    num_generations = 0
    n_tool_calls = 0
    while tool_usage_error and num_generations < self.max_generation_per_turn and n_tool_calls < self.max_tool_calls:
      num_generations += 1

      # Apply the chat template to get the string the model consumes
      context: str = tokenizer.apply_chat_template(
        self.messages,
        tools=tools,
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=self.enable_thinking
      )

      # Tokenize the context
      tokens = tokenizer(
        context,
        add_special_tokens=False,
        return_tensors="pt"
      ).to(self.model.device)
      prompt_length = tokens["input_ids"].shape[1]

      # Have the model complete the next part of the turn
      completed_tokens = model.generate(**tokens, max_new_tokens=self.max_new_tokens)

      # Unbatch and slice the prompt off
      response_tokens = completed_tokens[0,prompt_length:]

      # Extract the part that the model generated
      response = tokenizer.decode(response_tokens, skip_special_tokens=False)

      # Extract the tool calls.  parse_response looks through prefix=context for the start
      # of this current turn, then prepends response with it, and then parses both using
      # the template to construct the new messages.  tools contains the information about
      # the types that the tool expects, so it lets parse_response cast them correctly.
      reply_message = tokenizer.parse_response(response, prefix=context, tools=tools)

      # Execute each of the tool calls.
      name_to_tool = {tool.__name__: tool for tool in tools}
      tool_calls = reply_message.get("tool_calls", [])
      tool_usage_error = False
      tool_messages = []
      for tc in tool_calls:
        if n_tool_calls >= self.max_tool_calls:
          break

        name = tc["function"]["name"]
        kwargs = tc["function"]["arguments"]

        try:
          if name not in name_to_tool:
            raise ToolUsageError(f"There is no tool named {name}", None, kwargs)

          # Actually call the tool itself
          tool_output = name_to_tool[name](**kwargs)

        except (ToolUsageError, TypeError) as e:
          tool_output = f"Tool usage error: {e}"
          self.tool_errors.append(e)
          tool_usage_error = True

        # Keep looping over the other tool calls when we hit a tool error so that
        # the tools that are valid modify the negotiation state if needed, and the
        # agent only needs to regenerate the invalid tool call.

        tool_messages.append({"role": "tool", "content": tool_output})

        n_tool_calls += 1

      # In case we don't run all of the tool calls, only keep the ones that were run
      if len(tool_calls) > 0:
        reply_message["tool_calls"] = tool_calls[:len(tool_messages)]

      # Concat the new messages to the message list.  The loop generates again only after a tool usage error.
      self.messages = self.messages + [reply_message] + tool_messages
