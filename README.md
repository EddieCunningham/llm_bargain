# LLM Bargain

LLM Bargain simulates price negotiations between a buyer and a seller that are both language models. The simulator follows the bilateral trade setting of Bergemann et al. (2026). Each side holds a private reservation price, and the two sides alternate turns until one accepts an offer, one quits, or the round limit is reached. Agents act only through tool calls such as `make_offer`, `respond_to_offer`, `send_message`, and `quit_negotiation`. The longer goal of the project is to train these agents with reinforcement learning.

## Layout

| Path | Contents |
| --- | --- |
| `llm_bargain/engine.py` | The negotiation simulator, its event log, and the evaluation metrics |
| `llm_bargain/agent.py` | An agent that plays turns through a chat model and executes its tool calls |
| `llm_bargain/model.py` | Qwen3.5 chat models that generate with Hugging Face transformers or with a vLLM server |
| `llm_bargain/item.py` | Listed items and the loader for the Amazon price history data |
| `llm_bargain/prompts/` | The buyer and seller system prompts |
| `llm_bargain/run_negotiation.py` | Plays one negotiation between two Qwen3.5 agents |
| `llm_bargain/debug.py` | Opens a post-mortem pdb session on an uncaught exception at a terminal |
| `tests/` | Unit tests |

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
