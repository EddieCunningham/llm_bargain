import torch
from torch import Tensor
from llm_bargain import debug
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase
from pathlib import Path
import wadler_lindig as wl
import abc
from typing import Callable
from transformers import Qwen3_5Tokenizer, Qwen3_5ForCausalLM
from openai import OpenAI

class AbstractChatModel(abc.ABC):

  @abc.abstractmethod
  def apply_chat_template(self, messages: list[dict], tools: list[dict | Callable]) -> str:
    """
    Generate the context
    """
    raise NotImplementedError

  @abc.abstractmethod
  def generate_from_context(self, context: str, seed: int | None = None) -> str:
    """
    Generate the response.
    """
    raise NotImplementedError

  @abc.abstractmethod
  def parse_response(self, context: str, response: str, tools: list[dict | Callable]) -> dict:
    """
    Generate the response messages
    """
    raise NotImplementedError

class Qwen3p5ChatModel(AbstractChatModel):

  EOS_TOKENS = ["<|im_end|>", "<|endoftext|>"]

  # Sampling settings
  SAMPLING_PARAMS = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}

  QWEN_RESPONSE_TEMPLATE = {
    "defaults": {"role": "assistant"},
    "start_anchor": "<|im_start|>assistant\n",
    "fields": {
      "reasoning_content": {
        "open": "<think>", # Where thinking starts
        "close": "</think>" # Where thinking ends
      },
      "content": {
        "close": EOS_TOKENS, # Where the entire message ends
        "repeats": True,  # Handles text that appears before and after tool calls
        "join": "\n" # How to join the different parts of the text content
      },
      "tool_calls": {
        "open_pattern": r"<tool_call>\s*<function=(?P<name>[^>\s]+)>", # Where a tool call starts
        "close_pattern": r"</function>\s*</tool_call>", # Where a tool call ends
        "content": "xml-inline", # How to parse the content.  Matches Qwen3.5
        "content_args": {
          "tag_pattern": r"<parameter=(?P<key>[^>\s]+)>\n?(?P<value>.*?)\n?</parameter>", # Find the arg name and value passed to the tool call
        },
        "transform": { # What gets returned
          "type": "function", # What kind of tool call (here to match OpenAI message format)
          "function": {
            "name": "{name}", # Extracted from open pattern
            "arguments": "{content}" # Dict that xml-inline builds using tag_pattern
          },
        },
        "repeats": True # In case there are more than 1 tool calls
      }
    }
  }

  tokenizer: Qwen3_5Tokenizer
  model: Qwen3_5ForCausalLM

  def __init__(
    self,
    model_name: str="Qwen/Qwen3.5-4B",
    max_new_tokens: int=4096,
    enable_thinking: bool=True,
  ):
    self.tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, device_map="cuda")
    assert isinstance(model, Qwen3_5ForCausalLM)
    self.model = model

    self.model.generation_config.eos_token_id = [self.tokenizer.convert_tokens_to_ids(t) for t in Qwen3p5ChatModel.EOS_TOKENS]
    self.tokenizer.response_template = Qwen3p5ChatModel.QWEN_RESPONSE_TEMPLATE

    self.max_new_tokens = max_new_tokens
    self.enable_thinking = enable_thinking

  def apply_chat_template(self, messages: list[dict], tools: list[dict | Callable]) -> str:
    """
    Generate the context
    """
    context = self.tokenizer.apply_chat_template(
      messages,
      tools=tools,
      add_generation_prompt=True,
      tokenize=False,
      enable_thinking=self.enable_thinking
    )
    assert isinstance(context, str)
    return context

  def generate_from_context(self, context: str, seed: int | None = None) -> str:
    """
    Generate the response
    """

    # Seed torch's global generator
    if seed is not None:
      torch.manual_seed(seed)

    # Tokenize the context
    tokens = self.tokenizer(
      context,
      add_special_tokens=False,
      return_tensors="pt"
    ).to(self.model.device)
    prompt_length = tokens["input_ids"].shape[1]

    # Have the model complete the next part of the turn.
    completed_tokens = self.model.generate(  # pyright: ignore[reportAttributeAccessIssue]
      **tokens,
      max_new_tokens=self.max_new_tokens,
      do_sample=True,
      **Qwen3p5ChatModel.SAMPLING_PARAMS
    )

    # Unbatch and slice the prompt off
    response_tokens = completed_tokens[0,prompt_length:]

    # Extract the part that the model generated
    response = self.tokenizer.decode(response_tokens, skip_special_tokens=False)
    assert isinstance(response, str)
    return response

  def parse_response(self, context: str, response: str, tools: list[dict | Callable]) -> dict:
    """
    Generate the response messages
    """

    # Extract the tool calls.  parse_response looks through prefix=context for the start
    # of this current turn, then prepends response with it, and then parses both using
    # the template to construct the new messages.  tools contains the information about
    # the types that the tool expects, so it lets parse_response cast them correctly.
    reply_message = self.tokenizer.parse_response(response, prefix=context, tools=tools)
    assert isinstance(reply_message, dict)

    return reply_message

class VLLMQwen3p5ChatModel(AbstractChatModel):

  tokenizer: Qwen3_5Tokenizer

  def __init__(
    self,
    base_url: str="http://localhost:8000/v1",
    api_key: str="EMPTY",
    model_name: str="Qwen/Qwen3.5-4B",
    max_new_tokens: int=4096,
    enable_thinking: bool=True,
  ):

    self.tokenizer = AutoTokenizer.from_pretrained(model_name)
    self.tokenizer.response_template = Qwen3p5ChatModel.QWEN_RESPONSE_TEMPLATE
    self.eos_token_ids = [self.tokenizer.convert_tokens_to_ids(t) for t in Qwen3p5ChatModel.EOS_TOKENS]

    self.client = OpenAI(base_url=base_url, api_key=api_key)
    self.model_name = model_name
    self.max_new_tokens = max_new_tokens
    self.enable_thinking = enable_thinking

  def apply_chat_template(self, messages: list[dict], tools: list[dict | Callable]) -> str:
    """
    Generate the context
    """
    context = self.tokenizer.apply_chat_template(
      messages,
      tools=tools,
      add_generation_prompt=True,
      tokenize=False,
      enable_thinking=self.enable_thinking
    )
    assert isinstance(context, str)
    return context

  def generate_from_context(self, context: str, seed: int | None = None) -> str:
    """
    Generate the response
    """
    completion = self.client.completions.create(
      model=self.model_name,
      prompt=context,
      max_tokens=self.max_new_tokens,
      seed=seed,
      extra_body={
        "stop_token_ids": self.eos_token_ids, # Stop on <|im_end|> or <|endoftext|>
        "skip_special_tokens": False, # Keep <think>, <tool_call>, etc. in the text
        "include_stop_str_in_output": True, # Keep the final <|im_end|>, like the HF decode
        "add_special_tokens": False, # The chat template already built the full prompt
        **Qwen3p5ChatModel.SAMPLING_PARAMS,
      },
    )
    return completion.choices[0].text

  def parse_response(self, context: str, response: str, tools: list[dict | Callable]) -> dict:
    """
    Generate the response messages
    """
    reply_message = self.tokenizer.parse_response(response, prefix=context, tools=tools)
    assert isinstance(reply_message, dict)
    return reply_message