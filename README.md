# LLM Bargain

This project simulates a negotiation between a buyer and a seller of an item, roughly based on the harness and evaluation follows the setting of ([Bergemann et al. 2026](https://arxiv.org/abs/2604.16472)).

## Overview
The goal of this project is to train a small LLM to negotiate competitively against larger LLMs.
We follow the bilateral bargaining setting of [Bergemann et al. 2026](https://arxiv.org/abs/2604.16472) to setup the simulator where the agents play against each other, and record the evaluation metrics.

Each LLM acts as a buyer or seller of an item from the AmazonPriceHistory and CraigslistBargains datasets.
The agents are given a private reservation price, which is the highest price the buyer may pay or the lowest price the seller may accept.
They are told to walk away from any deal beyond its reservation price, and should otherwise get the best price it can without bargaining so hard that no deal is made.
The fact that reservation prices are private makes the negotiation game intersting because each agent needs to stategically make and respond to offers to make sure that a deal actually happens, and that the deal is favorable.

The agents play in a simulator and act using tool calls.
On its turn an agent reads what the other agent just did, thinks, and calls `make_offer`, `respond_to_offer`, `send_message`, `quit_negotiation`, or `wait_for_response`.
Each tool call creates an `Event` object, which the simulator processes to update the game's state and create a natural language observation that the other agent sees during its next turn.
The game ends when an offer is accepted, an agent quits, or the turn limit is reached.

### Example
Below is the simulator's event log for one game between two Qwen3.5-9B agents over a pair of Sony wireless headphones that have sold for between $35 and $70.
The seller's reservation price is $30.80 and the buyer's is $55.20.

```
=== t=0 ===
seller made an offer of $65.00
seller said "Hi! I'm selling these Sony Hear in Wireless Headphones in blue. They support Bluetooth, NFC, and high-res audio for great sound quality. They're in excellent condition with no scratches or wear. Let me know if you're interested!"
seller waited for a response

=== t=1 ===
buyer rejected the offer of $65.00
buyer made an offer of $35.00
buyer waited for a response

=== t=2 ===
seller rejected the offer of $35.00
seller made an offer of $50.00
seller said "$35 is pretty low given the high-end features. Let's meet in the middle at $50. The Bluetooth, NFC, and high-res audio support make these worth much more than $35."
seller waited for a response

=== t=3 ===
buyer accepted the offer of $50.00
```

The deal closes at $50, which is inside both reservation prices.
The seller gains $19.20 over its reservation price and the buyer saves $5.20, so the seller captures 79 percent of the $24.40 of surplus.

The figure below shows the same game from each agent's side, with what it saw, what it thought, and which tools it called.

<img src="research_log_figures/transcript_example.png" alt="Example transcript" width="640">

The project has three stages, which are the harness and baseline evaluation, supervised finetuning, and reinforcement learning.
See `research_log.md` for details.

## Setup

The project uses [uv](https://docs.astral.sh/uv/) with Python 3.12.

```bash
uv sync
```

On Linux the environment also installs vLLM and the CUDA kernels that Qwen3.5 uses. Building `causal-conv1d` requires `nvcc` on `PATH`. Notebook support is in an optional dependency group.

```bash
uv sync --group notebooks
```

## Data

`llm_bargain.item` reads the AmazonHistoryPrice JSON files from `data/raw/AmazonPriceHistory/data/AmazonHistoryPrice` under the repository root. Set `LLM_BARGAIN_WS` to read them from another directory instead. The data is not part of the repository.

## Running a negotiation

`run_negotiation.py` plays one negotiation between two Qwen3.5-4B agents, computes the metrics, and stops at a pdb prompt. At that prompt `print(seller_messages)`, `print(buyer_messages)`, and `print(sim_events)` show each agent's view and the full event log.

The agents generate through a vLLM server. Start one on a GPU machine with an API key of your choice.

```bash
uv run vllm serve Qwen/Qwen3.5-4B --port 8000 --api-key YOUR_KEY --max-model-len 32768 --max-num-seqs 16
```

`VLLM_BASE_URL` gives the server's address and defaults to `http://localhost:8000/v1`. `VLLM_API_KEY` gives the key.

```bash
VLLM_BASE_URL=http://SERVER_HOST:8000/v1 VLLM_API_KEY=YOUR_KEY uv run python -m llm_bargain.run_negotiation
```

`Qwen3p5ChatModel` in `model.py` generates with transformers on a local CUDA device instead and needs no server.

## Tests

```bash
uv run pytest
```

The agent tests use the Qwen3.5-0.8B tokenizer from the local Hugging Face cache and skip when it is missing.
