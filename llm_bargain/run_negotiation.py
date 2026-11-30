"""Play one negotiation between a Qwen3.5 seller and buyer, then stop at pdb to inspect the logs."""
import os
import torch
from llm_bargain import debug
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase
from pathlib import Path
from llm_bargain.agent import Agent
from llm_bargain.item import load_some_item
from llm_bargain.engine import NegotiationSimulator, compute_metrics
import wadler_lindig as wl
from llm_bargain.model import Qwen3p5ChatModel, VLLMQwen3p5ChatModel

# The vLLM server's address and API key come from the environment.
model = VLLMQwen3p5ChatModel(
  base_url=os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1"),
  api_key=os.environ.get("VLLM_API_KEY", "EMPTY"),
  model_name="Qwen/Qwen3.5-4B",
  max_new_tokens=4096,
  enable_thinking=True
)
# model = Qwen3p5ChatModel(model_name="Qwen/Qwen3.5-4B", max_new_tokens=4096, enable_thinking=True)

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
  model=model,
  system_prompt=make_prompt("seller", 900.0),
)
buyer = Agent(
  agent_name="buyer",
  reservation_price=1200.0,
  is_seller=False,
  model=model,
  system_prompt=make_prompt("buyer", 1200.0),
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
