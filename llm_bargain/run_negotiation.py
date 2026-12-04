"""Play one negotiation between a Qwen3.5 seller and buyer, then stop at pdb to inspect the logs."""
import os
import argparse
import functools
import json
import dataclasses
from enum import Enum
import torch
from llm_bargain import debug
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase
from pathlib import Path
from llm_bargain.agent import Agent
from llm_bargain.item import load_some_item, get_item_dataset, record_to_item, data_root, fetch_image
from llm_bargain.engine import NegotiationSimulator, run_simulations
import wadler_lindig as wl
from llm_bargain.model import Qwen3p5ChatModel, VLLMQwen3p5ChatModel
import numpy as np

"""
VLLM_API_KEY=YOUR_KEY uv run python -m llm_bargain.run_negotiation --item 42 --num-simulations 16 --random_seed 42 --seller-model Qwen/Qwen3.5-4B --seller-base-url http://SERVER_NODE:8000/v1
"""

@functools.cache
def load_item_dataset():
  """The item dataset, loaded once per process, since one process can run many settings through main."""
  return get_item_dataset()


@functools.cache
def make_model(model_name, base_url, api_key):
  """One chat model per server, so a process that runs many settings loads each tokenizer once."""
  return VLLMQwen3p5ChatModel(
    base_url=base_url,
    api_key=api_key,
    model_name=model_name,
    max_new_tokens=4096,
    enable_thinking=True
  )


STATUS_LINE_NOTE = "Every message you receive ends with a line in square brackets that gives the turn number and says which offer is open. Rely on that line to know where the negotiation stands.\n"


def main(argv: list[str] | None = None):

  parser = argparse.ArgumentParser(description="Play negotiations between a Qwen3.5 seller and buyer in parallel.")
  parser.add_argument("--num-simulations", type=int, default=16, help="Number of negotiations to run at once")
  parser.add_argument("--max_rounds", type=int, default=10, help="Max rounds to let the negotiation go on for")
  # Change. The status line that closes each observation can be turned off.
  parser.add_argument("--status-text", action=argparse.BooleanOptionalAction, default=True, help="Close each observation with a line that gives the turn number and says which offer is open")
  parser.add_argument("--item", type=int, default=10, help="Row of the combined AmazonHistoryPrice and CraigslistBargains dataset to negotiate over")
  parser.add_argument("--random_seed", type=int, default=42, help="Random seed")
  parser.add_argument("--output-dir", type=Path, default=None, help="Where to save the results. Defaults to runs/negotiations/<seller model>_vs_<buyer model>/item<item>_seed<seed> under the workspace")
  parser.add_argument("--seller-model", default="Qwen/Qwen3.5-4B", help="Model the seller uses, as the seller's vLLM server names it")
  parser.add_argument("--buyer-model", default=None, help="Model the buyer uses. Defaults to --seller-model")
  parser.add_argument("--seller-base-url", default=os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1"), help="vLLM server for the seller. Defaults to $VLLM_BASE_URL, then http://localhost:8000/v1")
  parser.add_argument("--buyer-base-url", default=None, help="vLLM server for the buyer. Defaults to --seller-base-url")
  args = parser.parse_args(argv)

  args.buyer_model = args.buyer_model or args.seller_model
  args.buyer_base_url = args.buyer_base_url or args.seller_base_url

  # Load the item
  items_df = load_item_dataset()
  record = items_df.iloc[[args.item]].to_dict("records")[0]
  item = record_to_item(record)

  api_key = os.environ.get("VLLM_API_KEY", "EMPTY")
  seller_model = make_model(args.seller_model, args.seller_base_url, api_key)
  buyer_model = make_model(args.buyer_model, args.buyer_base_url, api_key)

  def make_prompt(name, reservation_price):
    template = (Path(__file__).parent / "prompts" / f"{name}_system_prompt.txt").read_text()
    return template.format(
      item_name=item.name,
      item_description=item.description,
      historical_low=item.lowest_price,
      historical_high=item.highest_price,
      reservation_price=reservation_price,
      max_rounds=args.max_rounds,
      status_line_note=STATUS_LINE_NOTE if args.status_text else "",
    )

  # Numpy set random seed
  rng = np.random.default_rng(args.random_seed)

  # The agents' sampling seeds come from a second stream, so adding them leaves the sampled prices unchanged.
  agent_seed_rng = np.random.default_rng(np.random.SeedSequence(args.random_seed, spawn_key=(1,)))

  simulators = []
  for _ in range(args.num_simulations):

    # Numpy random sample.  Prices are rounded to cents so that the metrics use the same price the prompt shows.
    s = round(float(rng.uniform(item.lowest_price*0.6, item.lowest_price*0.9)), 2)
    b = round(float(rng.uniform(item.lowest_price*0.4, item.highest_price + (item.highest_price - item.lowest_price)*0.1)), 2)

    seller = Agent(
      agent_name="seller",
      reservation_price=s,
      is_seller=True,
      model=seller_model,
      system_prompt=make_prompt("seller", s),
      seed=int(agent_seed_rng.integers(2**31)),
    )
    buyer = Agent(
      agent_name="buyer",
      reservation_price=b,
      is_seller=False,
      model=buyer_model,
      system_prompt=make_prompt("buyer", b),
      seed=int(agent_seed_rng.integers(2**31)),
    )

    sim = NegotiationSimulator(buyer, seller, item, max_rounds=args.max_rounds, use_status_text=args.status_text)
    simulators.append(sim)

  # Run the simulation
  summaries = run_simulations(simulators)

  # Save off the item, each simulation summary, the messages for buyer and seller, and events for the simulator
  pairing = f"{args.seller_model.split('/')[-1]}_vs_{args.buyer_model.split('/')[-1]}"
  output_dir = args.output_dir or data_root() / "runs" / "negotiations" / pairing / f"item{args.item}_seed{args.random_seed}"
  output_dir.mkdir(parents=True, exist_ok=True)

  def to_json(obj, indent=2) -> str:
    # Enums are saved by name, and anything else json cannot encode is saved as its string.
    return json.dumps(obj, indent=indent, default=lambda o: o.name if isinstance(o, Enum) else str(o))

  config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
  (output_dir / "config.json").write_text(to_json(config))
  (output_dir / "item.json").write_text(to_json(dict(index=args.item, **dataclasses.asdict(item))))

  # A failed download only skips the photo, so the negotiation results below are still saved.
  # An item without an image has an empty URL, which urlopen rejects with ValueError.
  try:
    fetch_image(item.image_url).save(output_dir / "item.jpg")
  except (OSError, ValueError) as error:
    print(f"Could not save the item photo from {item.image_url}: {error}")

  # One summary per line
  with open(output_dir / "summaries.jsonl", "w") as f:
    for i, summary in enumerate(summaries):
      f.write(to_json(dict(simulation=i, **dataclasses.asdict(summary)), indent=None) + "\n")

  for i, sim in enumerate(simulators):
    sim_dir = output_dir / f"sim_{i:03d}"
    sim_dir.mkdir(exist_ok=True)

    # Raw chat messages for analysis, and the plain text versions for reading.
    (sim_dir / "seller_messages.json").write_text(to_json(sim.seller.messages))
    (sim_dir / "buyer_messages.json").write_text(to_json(sim.buyer.messages))
    sim.seller.read_messages(sim_dir / "seller_messages.txt")
    sim.buyer.read_messages(sim_dir / "buyer_messages.txt")

    # Events refer to their agent objects, so each one is saved with the agent's name in their place.
    events = [
      dict(
        timestamp=event.timestamp,
        agent=event.acting_agent.agent_name,
        tool_type=event.tool_type,
        data={key: value for key, value in event.data.items() if key != "agent"},
      )
      for event in sim.all_events
    ]
    (sim_dir / "events.json").write_text(to_json(events))
    sim.read_events(sim_dir / "events.txt")

  print(f"Saved {len(simulators)} simulations to {output_dir}")


if __name__ == "__main__":
  main()
