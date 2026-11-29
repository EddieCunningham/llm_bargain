"""Play one negotiation between a Qwen3.5 seller and buyer, then stop at pdb to inspect the logs."""
import torch
from llm_bargain import debug
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase
from pathlib import Path
from llm_bargain.agent import Agent
from llm_bargain.item import load_some_item
from llm_bargain.engine import NegotiationSimulator, compute_metrics
import wadler_lindig as wl

model_name = "Qwen/Qwen3.5-4B"
tok = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, device_map="cuda")

eos_tokens = ["<|im_end|>", "<|endoftext|>"]
model.generation_config.eos_token_id = [tok.convert_tokens_to_ids(t) for t in eos_tokens]

QWEN_RESPONSE_TEMPLATE = {
  "defaults": {"role": "assistant"},
  "start_anchor": "<|im_start|>assistant\n",
  "fields": {
    "reasoning_content": {
      "open": "<think>", # Where thinking starts
      "close": "</think>" # Where thinking ends
    },
    "content": {
      "close": eos_tokens, # Where the entire message ends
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

tok.response_template = QWEN_RESPONSE_TEMPLATE

def make_prompt(name, reservation_price):
  template = (Path(__file__).parent / "prompts" / f"{name}_system_prompt.txt").read_text()
  return template.format(
    item_name="Used Laptop",
    item_description="2021 13-inch laptop, light scratches.",
    historical_low=800,
    historical_high=1500,
    reservation_price=reservation_price,
    max_rounds=10,
  )

seller = Agent(
  agent_name="seller",
  reservation_price=900.0,
  is_seller=True,
  tokenizer=tok,
  model=model,
  system_prompt=make_prompt("seller", 900.0),
  enable_thinking=True
)
buyer = Agent(
  agent_name="buyer",
  reservation_price=1200.0,
  is_seller=False,
  tokenizer=tok,
  model=model,
  system_prompt=make_prompt("buyer", 1200.0),
  enable_thinking=True
)

item = load_some_item()
simulator = NegotiationSimulator(buyer, seller, item, max_rounds=10)

# Run the simulation
summary = simulator.run()

# Compute the evaluation metrics
metrics = compute_metrics([summary])

buyer_messages = buyer.read_messages()
seller_messages = seller.read_messages()
sim_events = simulator.read_events()

import pdb; pdb.set_trace()
