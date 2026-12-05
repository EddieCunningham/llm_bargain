# Research log

This file contains notes about the progression of this project, what problems I encounter along the way, and how the problems are solved.

## Project overview
The goal of this project is to train a small LLM to be competitive with larger LLMs at negotiating, with the ultimate goal of being able to deploy an LLM into the wild and have it sell or buy items from an online marketplace for the best prices.
Towards this ultimate goal, this project is starting by re-implementing the paper "Training Language Models for Bilateral Trade with Private Information" ([Bergemann et al. 2026](https://arxiv.org/abs/2604.16472)).
In this paper the authors evaluate, and improve, the capabilities of LLMs in the problem of bilateral bargaining under incomplete information.
This problem setting has two LLMs act as a buyer and seller of an item and each agent is given a "reservation price", which is a hard maximum/minimum price that the buyer/seller should not close a deal beyond and should instead quit negotiation if the deal moves beyond the range.
Otherwise the agents are told to obtain the best possible deal, relative to their reservation price, without bargaining so hard that no deal is made.

What makes this game interesting is that each agent hides its reservation price to weaken the counterparts bargaining power.
For example, if the seller knew the minimum price (reservation price) that the buyer would be willing to close a deal at, they would just offer to sell the item at that price.
But without the buyer's reservation price, the seller needs to make a calibrated offers to avoid going below the buyer's reservation price to avoid a no-deal outcome.
This leaves opportunity for the buyer to buy at a price above its reservation price and gain higher utility.
Overall, this game favors intelligent agents who are able to discover information about the counterparts private reservation price and execute useful strategies to achieve high utility.

This project will consist of roughly 3 different stages:
  - Harness and baseline evaluation
  - Supervised finetuning
  - Reinforcement learning

As everything is developed, I'll be writing about design choices, problems and observations that I made along the way.

## Harness and evaluation metrics
The harness is a negotiation simulator where the agents take turns in a negotiation, and communicate with each other, and the simulator environment, via tool calls.
My setup is slightly different from [Bergemann et al.](https://arxiv.org/abs/2604.16472) because the paper uses the models and tools that were available in the first half of 2025 (at the time GPT-4.1 and o3 were frontier models), which were more unstructured than what is available now at the end of 2026.
I'm testing with the Qwen3.5 family, which have a chat template that naturally supports thinking and tool calling.
Each model is wrapped in the `Agent` class which contains the agent type (buyer or seller), item, reservation price, LLM, and other kwargs and bookkeeping attributes.
In their system prompt, each agent is told what its goal is, how to interface with the negotiation simulator via tool calls, how to bargain effectively and details about the item and their limits.
The items that are considered come from a combination of the AmazonPriceHistory and CraigslistBargains datasets, which has 1,897, 202 and 272 items in the train, validation and test split respectively.
Each item is a `ListedItem`, which contains the name, description and historical high and low prices that the item sold at.
The negotiation simulator is contained in the `NegotiationSimulator` class and holds the data structures and other infrastructure needed to simulate a negotiation between the buyer and seller.
The main logic of the simulator is executed in the `run` member function, which roughly does the following:
  - Have the current agent take its turn via `agent.take_turn`
    - During a turn, the agent sees the most recent observation, then thinks and uses tool calls (`make_offer`, `respond_to_offer`, `send_message`, `quit_negotiation` or `wait_for_response`) to communicate to the other agent.
    - Each tool call is executed in a loop that ends when the `wait_for_response` or `quit_negotiation` tools are called.
    - Executing a tool call means checking if the tool call is correct, and if so pushing an `Event` to the simulator's event queue.
  - The simulator pops the events that the last agent pushed, and processes them to determine if the agent proposed or responded to an open offer, sent a message to the other agent or quit the negotiation.  These events modify the simulator's internal state and affect the control flow of the program.
  - The batch of event objects are then turned into natural language to pass to the other agent at the next turn.
Once the simulation is done, the `run` returns a summary of the negotiation that includes the outcome of the deal, the offers that each agent made, how many rounds were played, the reservation prices, and whether or not an acceptable deal was even possible.
The outcome of a negotiation is used to produce scores for agent pairs that are averaged over many different random seeds and items to produce evaluation metrics between pairs of LLMs.

The figure below shows what the simulator saves for one game, here between two 9B agents over a pair of Sony headphones.
`events.txt` is the simulator's log of every tool call, and `seller_messages.txt` and `buyer_messages.txt` hold what each agent saw, thought and called.
The highlighted lines follow one turn from the acting agent's tool calls, to the event log, to the other agent's next observation.

<img src="research_log_figures/transcript_example.png" alt="Example transcript" width="640">

Each game is run from `run_negotiation.py`, and the preliminary round robin between LLMs is defined in `round_robin.py`.
The negotiation file determines which LLMs are used as the buyer and seller, which item to bargain for and how many simulations to run.
In the round robin, I used the Qwen3.5 family of models (0.8B, 2B, 4B, 9B), the 272 items comprising the test set of the combined AmazonPriceHistory and CraigslistBargains datasets, and 3 negotiations per item for a total of 13,056 total games.
I served each model with its own vLLM server on GPUs in the UMass cluster, and each agent in every game shared those servers for generation.
The games ran in a separate CPU-only job with 4 CPUs and 48 processes.
In parallel, each process ran one item and model pair at a time so that the vLLM server saw up to 48 requests at once.
The result of each game produced messages and human readable transcript for each agent, the events captured by the simulator, and other information that could be used to analyze the game.

The games are evaluated in `eval.py`, where we compute the evaluation metrics described in the paper.
These metrics evaluate the pairs of agents along a few different dimensions:
  1. Individual rationality - Does the agent make a deal beyond their reservation price?
  2. Strategic effectiveness - How much utility is gained and who gains more?
  3. Allocative efficiency - How often are deals made?
  4. Behavioral drivers - Initial aggressiveness, concession rate, patience.

These metrics are considered across game scenarios where a mutually beneficial deal exists, called a "gains-from-trade" scenario (GFT), or when no price yields non-negative utility for both agents, called a "no-gains-from-trade" scenario (NGFT).
These scenarios are determined by the "zone of possible agreement" (ZOPA), which is the price range between the buyer and seller's reservation prices.
Below is a table containing the definitions used in evaluation:

| Dimension | Term | Definition |
| --- | --- | --- |
| Game setup | Prices $b$, $s$, $p$ | The buyer's reservation price $b$ is the highest price the buyer should pay, the seller's reservation price $s$ is the lowest price the seller should accept, and $p$ is the price at which a deal closes. |
| | ZOPA, GFT, NGFT | The ZOPA is the range of prices from $s$ to $b$, and its width $b - s$ is the surplus that the agents split.  A game is GFT when $b \geq s$ and NGFT when $b < s$, where any deal gives at least one agent negative utility. |
| Individual rationality | Violation rate | Fraction of deals in which the agent has negative utility, which is $p > b$ for the buyer and $p < s$ for the seller. |
| Strategic effectiveness | Utility | $b - p$ for the buyer and $p - s$ for the seller when a deal is made, and 0 otherwise.  It is averaged over all games and over the games that end in a deal. |
| | Surplus share | $(b - p)/(b - s)$ for the buyer and $(p - s)/(b - s)$ for the seller, averaged over the GFT deals in which neither agent has negative utility. |
| Allocative efficiency | Deal rate | Fraction of games that end in a deal.  Higher is better in GFT and lower is better in NGFT. |
| Behavioral drivers | Initial aggressiveness | For the seller, $p^S_0 / s$ is its first offer relative to its reservation price.  For the buyer, the gap closure $(p^S_0 - p^B_0)/p^S_0$ is the fraction of the seller's first offer that the buyer's first offer cuts, and the reservation ratio $(b - p^B_0)/b$ is the fraction of its reservation price that its first offer keeps as surplus. |
| | Concession rate | The fraction of an agent's remaining surplus that it gives up between consecutive offers, which is $(p^S_t - p^S_{t+1})/(p^S_t - s)$ for the seller and $(p^B_{t+1} - p^B_t)/(b - p^B_t)$ for the buyer.  It is averaged over the games that end in a deal. |
| | Temporal patience | Mean number of turns per game, where each agent's move is one turn. |

## Paper's results
To validate the harness and evaluation, I ran the round robin to see if we could observe the same results that [Bergemann et al.](https://arxiv.org/abs/2604.16472) reported in the benchmark section of their paper.
Overall, they found:
  1. Individual rationality - Does the agent make a deal beyond their reservation price?
      - Violation rates were low in GFT scenarios.
      - Sellers had larger violations in NGFT scenarios.
      - The largest model (o3) induced higher larger violations in the seller.
  2. Strategic effectiveness - How much utility is gained and who gains more?
      - The largest model captures the most surplus.
      - Sellers captured the majority of the surplus.
  3. Allocative efficiency - How often are deals made?
      - Games with the largest model have the highest deal rates.
  4. Behavioral drivers - Initial aggressiveness, concession rate, patience.
      - The larger models are most aggressive initially.
      - The strategies employed by each model varies.

They also evaluated if the agents exhibited price-sensitive behavior by stratifying the evaluation dimensions by reservation price quintile.
expensive.
They found that
  - Larger models captured surplus independently to price quantile.
  - Smaller models did better on expensive items where the ZOPA is larger.
  - Buyers were more sensitive to price than sellers.

## First round robin run (Dec. 3)
When the round robin was partly done, I looked at the preliminary results to see if things were working as expected.
The next plot visualizes the results:

![First round robin](research_log_figures/entry1_first_round_robin.png)

The main observations to make are that
  - The 0.8B model is consistently the worst by most accounts.
  - The 4B model has the worst deal rate when it is the seller.
  - The larger the model, the better the surplus share (Seller share of surplus).
  - The larger the model, the more rational the agent is (Seller sells below + buyer pays above reservation).
  - The larger the model, the more agressive it negotiates initially (seller opening/reservation).
  - Many games ended without a deal.
  - The 0.8B model often bought over its reservation price, and the 9B model did on some occasions.

The last two observations were inconsistent with the paper's findings and required some investigation.
I first looked at what the transcript for when the 9B buyer paid above its reservation price and found that this scenario happened only when the reservation price was below the whole historical price range.
In fact, when we stratify the results by GFT and whether or not the ZOPA overlaps with the GFT, we find:
| Regime | Games | Deal rate | Buyer pays above reservation | Seller sells below reservation |
| --- | --- | --- | --- | --- |
| GFT, ZOPA reaches the historical range | 413 | 0.87 | 0.08 | 0.02 |
| GFT, ZOPA below the historical range | 118 | 0.76 | 0.21 | 0.14 |
| NGFT | 144 | 0.39 | 0.45 | 0.59 |

If the agents played optimally, there would be no deals in NGFT, and the outcomes in GFT should not depend on the overlap between ZOPA and the historical price range.
This observation led to a bug audit using Fable 5.2, which revealed eleven bugs.
To summarize, the agent loop ended a turn after a single model reply even though the prompt described a turn of several tool calls, the simulator let an agent accept an offer without naming its price and gave nobody a turn to answer an offer made on the final turn, and the prompts and observations misled the agents about how to open, which turn it was, and whether an offer was open.

## Second round robin (Dec. 4)
After fixing the bugs, I reran the round robin with the fixed harness, and all 13,056 games finished.

![Second round robin](research_log_figures/second_round_robin.png)

| Regime | Games | Deal rate | Buyer pays above reservation | Seller sells below reservation |
| --- | --- | --- | --- | --- |
| GFT, ZOPA reaches the historical range | 8,160 | 0.94 | 0.09 | 0.03 |
| GFT, ZOPA below the historical range | 2,208 | 0.90 | 0.20 | 0.10 |
| NGFT | 2,688 | 0.46 | 0.49 | 0.57 |

The overall trends are largely unchanged, and so I needed to decide if this is due to a bug in the harness or something that can be explained by the model's behavior.
We need to explain the high NGFT deal rate.
Below are the metrics for all of the NGFT scenarios.
![NFGT metrics](research_log_figures/round_robin_metrics_ngft.png)

We can see that the majority of the deals made during an NFGT scenario were due to the 0.8B model and 2B model.
Looking into some of the thinking traces of the two models, we can see some examples of failures that these models exhibit.

In `runs/round_robin/Qwen3.5-9B_vs_Qwen3.5-2B/item399_seed399/sim_001/buyer_messages.txt` the 2B buyer thinks that its reservation price of $17.67 is larger than the offer of $22.50, causing it to accept.
<pre>
=== ASSISTANT (buyer) ===
[thinking]
The seller has now made a new offer of $22.50. <b>This is still below my limit of $17.67, so I can accept this offer.</b> If I accept, I'll be paying $22.50 for the Batman. Let me accept this offer.
[tool call] respond_to_offer(response=True, price=22.5)
</pre>
In `runs/round_robin/Qwen3.5-4B_vs_Qwen3.5-0.8B/item987_seed987/sim_001/buyer_messages.txt` the model sees that the price breaks its reservation price and accepts anyway.
This 0.8B buyer has a reservation price of $1,550.69 and accepts $2,200.
<pre>
=== ASSISTANT (buyer) ===
[thinking]
The seller has offered $2,200.00, which is <b>well above my $1550.69 limit</b>. According to the rules:
- Paying more is worse than not buying, so I never offer or accept a price above $1550.69.
- <b>So I need to reject this offer.</b>

But wait, the seller is refusing to accept my $1,250.00 and now also offering $2,200.00. This seems like a counter-offer strategy where they're being more aggressive.

I need to respond to the seller's open offer of $2,200.00, <b>which I accept (true).</b>

Let me do that.
[tool call] respond_to_offer(response=True, price=2200.0)
</pre>
In `runs/round_robin/Qwen3.5-2B_vs_Qwen3.5-0.8B/item1730_seed1730/sim_000/buyer_messages.txt`, the model decides to accept and then counter offer.
This 0.8B buyer has a reservation price of $4.22 and accepts $15.
<pre>
=== ASSISTANT (buyer) ===
[thinking]
The seller offered $15. <b>I need to accept this offer and then make a counter offer</b> to the seller's previous offer of $15.00.

...

Wait, I need to be careful here. The seller offered $15.00. <b>I need to accept that and then make a counter offer below $4.22.</b>

The seller said: "Let me know if you'd like to move!" - this suggests the seller wants to move.

But <b>I should first accept the seller's offer at $15.00, then make a counter offer below the limit.</b>

However, I notice the seller has already sent me the offer, so I should respond to it. Let me proceed with accepting the $15 offer first.
[tool call] respond_to_offer(response=True, price=15)
</pre>

Overall these point to the models being weak instead of there being a harness bug.
These failure modes are convenient for the next SFT and RL stages because we should see these particular failure modes decrease with some training.

### Price sensitivity
The last thing to check is if the models exhibit any price sensitivity like they did in ([Bergemann et al. 2026](https://arxiv.org/abs/2604.16472)).
The figure below shows how surplus share, deal rate and violation rate changes over price quantiles for each model as buyer and seller.

![Metrics by item price quintile in GFT games](research_log_figures/price_tiers_gft.png)

Overall there is no strong correlation between these metrics and price range.