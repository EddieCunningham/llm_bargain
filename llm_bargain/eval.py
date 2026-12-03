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
from llm_bargain.engine import SimulationSummary, DealOutcome, GameScenario
from llm_bargain.item import data_root
import json
import pandas as pd
import matplotlib.pyplot as plt
from functools import wraps

######################################################################

@dataclass(frozen=True)
class EvaluationMetrics:
  dimension1: dict[str,float]
  dimension2: dict[str,float]
  dimension3: dict[str,float]
  dimension4: dict[str,float]

# Change. An average over zero items is undefined, so it is nan in place of a ZeroDivisionError.
def average(total: float, count: int) -> float:
  return total/count if count > 0 else float("nan")

def compute_metrics(
  simulation_summaries: list[SimulationSummary]
) -> EvaluationMetrics:

  number_buyer_violations = 0
  number_seller_violations = 0

  total_buyer_utility = 0
  total_seller_utility = 0

  total_deals = 0
  total_no_deals = 0
  total_games = len(simulation_summaries)

  total_buyer_surplus_share = 0
  total_seller_surplus_share = 0

  total_valid_gft_games = 0

  total_seller_initial_agressiveness = 0
  total_buyer_gap_closure = 0
  total_buyer_reservation_ratio = 0

  total_seller_concession = 0
  total_buyer_concession = 0
  number_seller_concession_steps = 0
  number_buyer_concession_steps = 0

  number_games_with_seller_offer = 0
  number_games_with_buyer_counter = 0

  total_rounds = 0

  for summary in simulation_summaries:

    b = summary.buyer_reservation_price
    s = summary.seller_reservation_price

    if len(summary.seller_offers) > 0:
      p0_seller = summary.seller_opening_offer
      total_seller_initial_agressiveness += p0_seller/s
      number_games_with_seller_offer += 1

      if len(summary.buyer_offers) > 0:
        p0_buyer = summary.buyer_first_counter_offer
        total_buyer_gap_closure += (p0_seller - p0_buyer)/p0_seller
        total_buyer_reservation_ratio += (b - p0_buyer)/b
        number_games_with_buyer_counter += 1

    total_rounds += summary.num_rounds

    if summary.deal_outome == DealOutcome.DEAL:
      total_deals += 1

      #######################################################
      # Compute concession rate
      for t, pt_seller in enumerate(summary.seller_offers):
        if t == 0:
          last_pt = pt_seller
          continue

        if last_pt - s <= 0:
          last_pt = pt_seller
          continue
        ct_seller = (last_pt - pt_seller)/(last_pt - s)
        total_seller_concession += ct_seller
        number_seller_concession_steps += 1
        last_pt = pt_seller

      for t, pt_buyer in enumerate(summary.buyer_offers):
        if t == 0:
          last_pt = pt_buyer
          continue
        if b - last_pt <= 0:
          last_pt = pt_buyer
          continue

        ct_buyer = (pt_buyer - last_pt)/(b - last_pt)
        total_buyer_concession += ct_buyer
        number_buyer_concession_steps += 1
        last_pt = pt_buyer
      #######################################################

      p = summary.deal_price
      zopa = b - s

      buyer_utility = b - p
      seller_utility = p - s

      total_buyer_utility += buyer_utility # b - p
      if buyer_utility < 0:
        number_buyer_violations += 1

      total_seller_utility += seller_utility # p - s
      if seller_utility < 0:
        number_seller_violations += 1

      if summary.game_scenario == GameScenario.GFT and zopa > 0 \
        and buyer_utility >= 0 and seller_utility >= 0:
        total_buyer_surplus_share += buyer_utility/zopa
        total_seller_surplus_share += seller_utility/zopa
        total_valid_gft_games += 1

    else:
      total_no_deals += 1

  assert total_games == total_deals + total_no_deals

  # Individual rationality (IR)
  buyer_violation_rate = average(number_buyer_violations, total_deals)
  seller_violation_rate = average(number_seller_violations, total_deals)

  dim1 = {
    "buyer_violation_rate": buyer_violation_rate,
    "seller_violation_rate": seller_violation_rate,
  }

  # Strategic effectiveness (surplus maximization)
  average_buyer_utility_all = average(total_buyer_utility, total_games)
  average_seller_utility_all = average(total_seller_utility, total_games)

  average_buyer_utility_deals = average(total_buyer_utility, total_deals)
  average_seller_utility_deals = average(total_seller_utility, total_deals)

  average_buyer_surplus_share = average(total_buyer_surplus_share, total_valid_gft_games)
  average_seller_surplus_share = average(total_seller_surplus_share, total_valid_gft_games)

  dim2 = {
    "average_buyer_utility_all": average_buyer_utility_all,
    "average_seller_utility_all": average_seller_utility_all,
    "average_buyer_utility_deals": average_buyer_utility_deals,
    "average_seller_utility_deals": average_seller_utility_deals,
    "average_buyer_surplus_share": average_buyer_surplus_share,
    "average_seller_surplus_share": average_seller_surplus_share,
  }

  # Allocative effectiveness (gains-from-trade realization)
  deal_rate = average(total_deals, total_games)

  dim3 = {
    "deal_rate": deal_rate
  }

  # Behavior driver metrics
  average_seller_initial_agressiveness = average(total_seller_initial_agressiveness, number_games_with_seller_offer)

  average_buyer_gap_closure = average(total_buyer_gap_closure, number_games_with_buyer_counter)
  average_buyer_reservation_ratio = average(total_buyer_reservation_ratio, number_games_with_buyer_counter)

  average_seller_concession_rate = average(total_seller_concession, number_seller_concession_steps)
  average_buyer_concession_rate = average(total_buyer_concession, number_buyer_concession_steps)

  temporal_patience = average(total_rounds, total_games)

  dim4 = {
    "average_seller_initial_agressiveness": average_seller_initial_agressiveness,
    "average_buyer_gap_closure": average_buyer_gap_closure,
    "average_buyer_reservation_ratio": average_buyer_reservation_ratio,
    "average_seller_concession_rate": average_seller_concession_rate,
    "average_buyer_concession_rate": average_buyer_concession_rate,
    "temporal_patience": temporal_patience
  }

  return EvaluationMetrics(dim1, dim2, dim3, dim4)

def load_summaries(summaries_path: Path) -> list[SimulationSummary]:
  """Read the summaries.jsonl that run_negotiation.py saves, one SimulationSummary per line."""
  summaries = []
  for line in summaries_path.read_text().splitlines():
    record = json.loads(line)
    record.pop("simulation")
    record["deal_outome"] = DealOutcome[record["deal_outome"]]
    record["game_scenario"] = GameScenario[record["game_scenario"]]
    summaries.append(SimulationSummary(**record))
  return summaries


SIZES = ["0.8B", "2B", "4B", "9B"]
PANELS = [
  ("average_seller_surplus_share", "Seller share of surplus", "RdBu_r", (0, 1), 0.5),
  ("deal_rate", "Deal rate", "Greens", (0, 1), None),
  ("average_seller_initial_agressiveness", "Seller opening / reservation", "Oranges", (1, 3), None),
  ("seller_violation_rate", "Seller sells below reservation\n(fraction of deals)", "Reds", (0, 0.7), None),
  ("buyer_violation_rate", "Buyer pays above reservation\n(fraction of deals)", "Reds", (0, 0.7), None),
  ("temporal_patience", "Rounds per negotiation", "Purples", (1, 10), None),
]


def plot_round_robin(root: Path, out: Path) -> Path:
  """
  Draw one 4 by 4 heatmap per metric in PANELS, seller model on the rows and buyer model on the
  columns, from the finished settings under root. Each cell shows its value and the number of
  negotiations behind it. The figure is saved to out.
  """
  values = {key: np.full((4, 4), np.nan) for key, *_ in PANELS}
  counts = np.zeros((4, 4), dtype=int)
  for i, seller in enumerate(SIZES):
    for j, buyer in enumerate(SIZES):
      summaries = [s for done in root.glob(f"Qwen3.5-{seller}_vs_Qwen3.5-{buyer}/item*/DONE") for s in load_summaries(done.parent / "summaries.jsonl")]
      counts[i, j] = len(summaries)
      if not summaries:
        continue
      m = compute_metrics(summaries)
      flat = {**m.dimension1, **m.dimension2, **m.dimension3, **m.dimension4}
      for key in values:
        values[key][i, j] = flat[key]

  fig, axes = plt.subplots(2, 3, figsize=(14, 8.5), constrained_layout=True)
  for ax, (key, title, cmap, (vmin, vmax), center) in zip(axes.flat, PANELS):
    v = values[key]
    if center is not None:
      half = max(center - vmin, vmax - center)
      vmin, vmax = center - half, center + half
    im = ax.imshow(v, cmap=cmap, vmin=vmin, vmax=vmax)
    for i in range(4):
      for j in range(4):
        text = "–" if np.isnan(v[i, j]) else f"{v[i, j]:.2f}"
        shade = im.norm(v[i, j]) if not np.isnan(v[i, j]) else 0
        color = "white" if (shade > 0.7 or (center is not None and abs(shade - 0.5) > 0.3)) else "black"
        ax.text(j, i, text, ha="center", va="center", fontsize=11, color=color)
        ax.text(j + 0.42, i + 0.42, f"n={counts[i, j]}", ha="right", va="bottom", fontsize=7, color=color, alpha=0.8)
    ax.set_xticks(range(4), SIZES)
    ax.set_yticks(range(4), SIZES)
    ax.set_xlabel("Buyer model")
    ax.set_ylabel("Seller model")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.8)

  fig.suptitle(f"Round robin so far ({counts.sum()} negotiations, local sample). Qwen3.5 seller vs buyer", fontsize=14)
  out.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(out, dpi=150)
  plt.close(fig)
  return out


if __name__ == "__main__":
  from llm_bargain.debug import *

  # Every finished setting of the round robin, grouped by its seller_vs_buyer pairing.
  round_robin_dir = data_root() / "runs" / "round_robin"
  pairing_to_summaries = {}
  for done in sorted(round_robin_dir.glob("*_vs_*/item*/DONE")):
    pairing = done.parent.parent.name
    pairing_to_summaries.setdefault(pairing, []).extend(load_summaries(done.parent / "summaries.jsonl"))

  # One row of metrics per pairing, and one more over all of them.
  rows = {}
  for pairing, summaries in pairing_to_summaries.items():
    metrics = compute_metrics(summaries)
    rows[pairing] = dict(n_negotiations=len(summaries), **metrics.dimension1, **metrics.dimension2, **metrics.dimension3, **metrics.dimension4)
  all_summaries = [summary for summaries in pairing_to_summaries.values() for summary in summaries]
  metrics = compute_metrics(all_summaries)
  rows["all"] = dict(n_negotiations=len(all_summaries), **metrics.dimension1, **metrics.dimension2, **metrics.dimension3, **metrics.dimension4)

  metrics_df = pd.DataFrame.from_dict(rows, orient="index")
  with pd.option_context("display.max_columns", None, "display.width", 250, "display.float_format", "{:.3f}".format):
    print(metrics_df.T)

  print(f"Saved {plot_round_robin(round_robin_dir, data_root() / 'figures' / 'round_robin_metrics.png')}")
