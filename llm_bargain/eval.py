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
  # The number of instances each metric averages over, by metric key. These are games for the
  # per-game averages, deals for the per-deal averages, and concession steps for the concession rates.
  counts: dict[str,int]
  # The number of instances in which the event of a rate metric occurred, by metric key. A rate
  # is its occurrences divided by its count, and only the rate metrics have an entry.
  occurrences: dict[str,int]

# An average over zero items is undefined, so it is nan.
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
      last_pt = 0.0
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
      assert p is not None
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

  counts = {
    "buyer_violation_rate": total_deals,
    "seller_violation_rate": total_deals,
    "average_buyer_utility_all": total_games,
    "average_seller_utility_all": total_games,
    "average_buyer_utility_deals": total_deals,
    "average_seller_utility_deals": total_deals,
    "average_buyer_surplus_share": total_valid_gft_games,
    "average_seller_surplus_share": total_valid_gft_games,
    "deal_rate": total_games,
    "average_seller_initial_agressiveness": number_games_with_seller_offer,
    "average_buyer_gap_closure": number_games_with_buyer_counter,
    "average_buyer_reservation_ratio": number_games_with_buyer_counter,
    "average_seller_concession_rate": number_seller_concession_steps,
    "average_buyer_concession_rate": number_buyer_concession_steps,
    "temporal_patience": total_games,
  }

  occurrences = {
    "buyer_violation_rate": number_buyer_violations,
    "seller_violation_rate": number_seller_violations,
    "deal_rate": total_deals,
  }

  return EvaluationMetrics(dim1, dim2, dim3, dim4, counts, occurrences)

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


class Regime(Enum):
  """
  Where the zone of possible agreement sits relative to the item's market range.

  The seller's reservation price is sampled below the lowest market price, so the zone reaches the
  market range exactly when the buyer's reservation price is at or above the lowest market price.
  A buyer below that price who can still afford the seller's reservation price has a zone that
  lies entirely under the market range. Each value is the label shown in reports.
  """
  GFT_IN_RANGE = "Gains from trade, zone reaches the market range"
  GFT_BELOW_RANGE = "Gains from trade, zone below the market range"
  NGFT = "No gains from trade"


def classify_regime(summary: SimulationSummary, lowest_price: float) -> Regime:
  """The regime of one negotiation, given the lowest market price of its item."""
  if summary.game_scenario == GameScenario.NGFT:
    return Regime.NGFT
  if summary.buyer_reservation_price < lowest_price:
    return Regime.GFT_BELOW_RANGE
  return Regime.GFT_IN_RANGE


def load_setting(setting_dir: Path) -> list[tuple[SimulationSummary, Regime]]:
  """
  Read one finished setting that run_negotiation.py saved, and pair each summary with its regime.
  The lowest market price comes from the setting's item.json.
  """
  lowest_price = json.loads((setting_dir / "item.json").read_text())["lowest_price"]
  return [(summary, classify_regime(summary, lowest_price)) for summary in load_summaries(setting_dir / "summaries.jsonl")]


def reference_price(setting_dir: Path) -> float:
  """The reference price of a setting's item, which is the midpoint of its market range."""
  item = json.loads((setting_dir / "item.json").read_text())
  return (item["lowest_price"] + item["highest_price"])/2


def price_quintile_edges(root: Path) -> np.ndarray:
  """
  The six reference prices that bound the five price quintiles of the items under root. The first
  and last are the cheapest and the most expensive item, and the four between them cut the items
  into five equal groups. An item counts once however many pairings played it.
  """
  prices = {}
  for done in root.glob("*_vs_*/item*/DONE"):
    prices.setdefault(done.parent.name, reference_price(done.parent))
  return np.quantile(np.array(list(prices.values())), np.linspace(0, 1, 6))


def dollars(price: float) -> str:
  """
  A price in whole dollars for figure text. The dollar sign is escaped, since matplotlib typesets
  the text between two bare dollar signs as math.
  """
  return f"\\${price:,.0f}"


def price_quintile(price: float, edges: np.ndarray) -> int:
  """
  The quintile of a reference price, from 0 for the cheapest fifth of the items to 4 for the most
  expensive fifth. A price on a cut point belongs to the lower quintile.
  """
  return int(np.searchsorted(edges[1:-1], price, side="left"))


SIZES = ["0.8B", "2B", "4B", "9B"]
# Each panel is a metric key, a title, a colormap, a color range, a center for diverging colormaps,
# and the unit of the instances that the metric averages over.
PANELS = [
  ("average_seller_surplus_share", "Seller share of surplus", "RdBu_r", (0, 1), 0.5, "deals"),
  ("deal_rate", "Deal rate", "Greens", (0, 1), None, "games"),
  ("average_seller_initial_agressiveness", "Seller opening / reservation", "Oranges", (1, 3), None, "games"),
  ("seller_violation_rate", "Seller sells below reservation\n(fraction of deals)", "Reds", (0, 0.7), None, "deals"),
  ("buyer_violation_rate", "Buyer pays above reservation\n(fraction of deals)", "Reds", (0, 0.7), None, "deals"),
  ("temporal_patience", "Rounds per negotiation", "Purples", (1, 10), None, "games"),
]
# The metrics that are rates, each the number of occurrences of an event over a number of instances.
RATE_METRICS = ("deal_rate", "seller_violation_rate", "buyer_violation_rate")
# The scenario named in the title of a figure that covers every negotiation.
ALL_SCENARIOS = "All game scenarios"


def round_robin_grids(root: Path, regime: Regime | None = None, quintile: int | None = None) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray, dict[str, np.ndarray]]:
  """
  Compute each metric in PANELS for every pairing of SIZES, seller model on the rows and buyer model
  on the columns, from the finished settings under root. A regime keeps only the negotiations in
  that regime, and None keeps all of them. A quintile from 0 to 4 keeps only the negotiations over
  items in that price quintile, and None keeps all of them.

  Returns the metric grids by key, the support grids by key, the grid of negotiation counts, and
  the occurrence grids by key. A support grid holds the number of instances that each cell of its
  metric averages over, which is the number of deals for a per-deal metric and the number of games
  for a per-game metric. An occurrence grid exists for each rate metric and holds the number of
  those instances in which the event occurred, so a rate is its occurrences over its support.
  A pairing with no negotiations has nan in every metric grid and zero in every other grid.
  """
  values = {key: np.full((4, 4), np.nan) for key, *_ in PANELS}
  supports = {key: np.zeros((4, 4), dtype=int) for key, *_ in PANELS}
  occurrences = {key: np.zeros((4, 4), dtype=int) for key, *_ in PANELS if key in RATE_METRICS}
  counts = np.zeros((4, 4), dtype=int)
  edges = price_quintile_edges(root) if quintile is not None else None
  for i, seller in enumerate(SIZES):
    for j, buyer in enumerate(SIZES):
      settings = [done.parent for done in root.glob(f"Qwen3.5-{seller}_vs_Qwen3.5-{buyer}/item*/DONE")]
      if edges is not None:
        settings = [setting for setting in settings if price_quintile(reference_price(setting), edges) == quintile]
      games = [game for setting in settings for game in load_setting(setting)]
      summaries = [summary for summary, game_regime in games if regime is None or game_regime == regime]
      counts[i, j] = len(summaries)
      if not summaries:
        continue
      m = compute_metrics(summaries)
      flat = {**m.dimension1, **m.dimension2, **m.dimension3, **m.dimension4}
      for key in values:
        values[key][i, j] = flat[key]
        supports[key][i, j] = m.counts[key]
      for key in occurrences:
        occurrences[key][i, j] = m.occurrences[key]
  return values, supports, counts, occurrences


def plot_round_robin(root: Path, out: Path, regime: Regime | None = None, quintile: int | None = None) -> Path:
  """
  Draw one 4 by 4 heatmap per metric in PANELS, seller model on the rows and buyer model on the
  columns, from the finished settings under root. Each cell shows its value and, in its bottom
  right corner, the instances behind it. A rate shows its occurrences out of its games or deals,
  such as 221 of 481, and an average shows the number of games or deals it averages over. The
  title opens with the game scenario that the figure covers. A regime restricts the figure to the
  negotiations in that regime, and None covers every negotiation. A quintile restricts the figure
  to the items in that price quintile, and the title then gives the quintile and its range of
  reference prices. The figure is saved to out.
  """
  values, supports, counts, occurrences = round_robin_grids(root, regime, quintile)

  fig, axes = plt.subplots(2, 3, figsize=(14, 8.5), constrained_layout=True)
  for ax, (key, title, cmap, (vmin, vmax), center, unit) in zip(axes.flat, PANELS):
    v = values[key]
    if center is not None:
      half = max(center - vmin, vmax - center)
      vmin, vmax = center - half, center + half
    im = ax.imshow(v, cmap=cmap, vmin=vmin, vmax=vmax)
    for i in range(4):
      for j in range(4):
        # A cell without data is drawn blank, so its text is black. A colored cell takes the text
        # color that contrasts with it.
        empty = np.isnan(v[i, j])
        text = "-" if empty else f"{v[i, j]:.2f}"
        shade = 0 if empty else im.norm(v[i, j])
        color = "white" if not empty and (shade > 0.7 or (center is not None and abs(shade - 0.5) > 0.3)) else "black"
        ax.text(j, i, text, ha="center", va="center", fontsize=11, color=color)
        support = supports[key][i, j]
        if key in occurrences and support > 0:
          support_text = f"{occurrences[key][i, j]:,} of {support:,}"
        else:
          support_text = f"{support:,} {unit if support != 1 else unit[:-1]}"
        ax.text(j + 0.42, i + 0.42, support_text, ha="right", va="bottom", fontsize=7, color=color, alpha=0.8)
    ax.set_xticks(range(4), SIZES)
    ax.set_yticks(range(4), SIZES)
    ax.set_xlabel("Buyer model")
    ax.set_ylabel("Seller model")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.8)

  scenario = regime.value if regime is not None else ALL_SCENARIOS
  if quintile is not None:
    edges = price_quintile_edges(root)
    scenario += f", price quintile Q{quintile + 1} (reference price {dollars(edges[quintile])} to {dollars(edges[quintile + 1])})"
  title = f"{scenario}\nQwen3.5 round robin, seller vs buyer, {counts.sum():,} negotiations"
  fig.suptitle(title, fontsize=14)
  out.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(out, dpi=150)
  plt.close(fig)
  return out


# Each tier panel is a metric key for the buyer, the matching key for the seller, and a title.
TIER_PANELS = [
  ("average_buyer_surplus_share", "average_seller_surplus_share", "Share of surplus"),
  ("deal_rate", "deal_rate", "Deal rate"),
  ("buyer_violation_rate", "seller_violation_rate", "Own violation rate (fraction of deals)"),
]
# One color per model size, light to dark with size.
TIER_COLORS = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
# The scenario named in the title of a tier figure, by the game scenario it keeps.
TIER_SCENARIOS = {GameScenario.GFT: "Gains from trade", GameScenario.NGFT: "No gains from trade", None: ALL_SCENARIOS}


def price_tier_metrics(root: Path, scenario: GameScenario | None = GameScenario.GFT) -> dict[str, dict[str, list[EvaluationMetrics | None]]]:
  """
  Compute the metrics of every model in each role for each price quintile, from the finished
  settings under root. The result is indexed by role, then by model size, and holds one entry per
  quintile from the cheapest to the most expensive. An entry pools the model's games in that role
  against every opponent, and it is None when the model played no such game. A scenario keeps only
  the negotiations of that game scenario, and None keeps all of them.
  """
  edges = price_quintile_edges(root)
  games = {role: {size: [[] for _ in range(5)] for size in SIZES} for role in ("seller", "buyer")}
  for done in root.glob("*_vs_*/item*/DONE"):
    seller, buyer = [name.removeprefix("Qwen3.5-") for name in done.parent.parent.name.split("_vs_")]
    if seller not in SIZES or buyer not in SIZES:
      continue
    quintile = price_quintile(reference_price(done.parent), edges)
    summaries = [summary for summary, _ in load_setting(done.parent) if scenario is None or summary.game_scenario == scenario]
    games["seller"][seller][quintile].extend(summaries)
    games["buyer"][buyer][quintile].extend(summaries)
  return {
    role: {size: [compute_metrics(summaries) if summaries else None for summaries in by_quintile] for size, by_quintile in by_size.items()}
    for role, by_size in games.items()
  }


def plot_price_tiers(root: Path, out: Path, scenario: GameScenario | None = GameScenario.GFT) -> Path:
  """
  Draw each metric in TIER_PANELS against the price quintile of the item, with one line per model.
  The top row takes each model as the buyer and the bottom row takes it as the seller, pooled over
  its opponents. The title opens with the game scenario that the figure covers. The figure is saved
  to out.
  """
  tiers = price_tier_metrics(root, scenario)
  edges = price_quintile_edges(root)
  labels = [f"Q{q + 1}\n{dollars(edges[q])} to\n{dollars(edges[q + 1])}" for q in range(5)]

  fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), constrained_layout=True)
  for row, role in enumerate(("buyer", "seller")):
    for col, (buyer_key, seller_key, title) in enumerate(TIER_PANELS):
      ax = axes[row, col]
      key = buyer_key if role == "buyer" else seller_key
      for size, color in zip(SIZES, TIER_COLORS):
        flat = [{**m.dimension1, **m.dimension2, **m.dimension3, **m.dimension4} if m is not None else None for m in tiers[role][size]]
        ys = [f[key] if f is not None else np.nan for f in flat]
        ax.plot(range(5), ys, color=color, marker="o", lw=2, ms=6, label=size)
      ax.set_xticks(range(5), labels, fontsize=8)
      ax.set_ylim(0, 1)
      ax.set_title(f"{title}, model as {role}", fontsize=11)
      ax.grid(axis="y", color="#e6e6e6")
      ax.set_axisbelow(True)
      ax.spines[["top", "right"]].set_visible(False)
  axes[0, 0].legend(title="Model", frameon=False, ncols=4, loc="upper left")
  for ax in axes[1]:
    ax.set_xlabel("Price quintile of the item (reference price)")

  n_games = sum(m.counts["deal_rate"] for by_quintile in tiers["buyer"].values() for m in by_quintile if m is not None)
  fig.suptitle(f"{TIER_SCENARIOS[scenario]}\nQwen3.5 round robin by item price quintile, {n_games:,} negotiations", fontsize=14)
  out.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(out, dpi=150)
  plt.close(fig)
  return out


if __name__ == "__main__":
  from llm_bargain.debug import *

  # Every finished setting of the round robin, grouped by its seller_vs_buyer pairing.
  round_robin_dir = data_root() / "runs" / "round_robin"
  pairing_to_summaries = {}
  regime_to_summaries = {regime: [] for regime in Regime}
  for done in sorted(round_robin_dir.glob("*_vs_*/item*/DONE")):
    pairing = done.parent.parent.name
    for summary, regime in load_setting(done.parent):
      pairing_to_summaries.setdefault(pairing, []).append(summary)
      regime_to_summaries[regime].append(summary)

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

  # One row of metrics per regime, over all pairings.
  regime_rows = {}
  for regime, summaries in regime_to_summaries.items():
    metrics = compute_metrics(summaries)
    regime_rows[regime.value] = dict(n_negotiations=len(summaries), **metrics.dimension1, **metrics.dimension2, **metrics.dimension3, **metrics.dimension4)
  regime_df = pd.DataFrame.from_dict(regime_rows, orient="index")
  with pd.option_context("display.max_columns", None, "display.width", 250, "display.float_format", "{:.3f}".format):
    print(regime_df.T)

  # One figure over all negotiations, and one per regime.
  figures_dir = data_root() / "figures"
  print(f"Saved {plot_round_robin(round_robin_dir, figures_dir / 'round_robin_metrics.png')}")
  for regime in Regime:
    print(f"Saved {plot_round_robin(round_robin_dir, figures_dir / f'round_robin_metrics_{regime.name.lower()}.png', regime)}")

  # One figure per price quintile, and one figure of each model's metrics across the quintiles
  # for each game scenario.
  for quintile in range(5):
    print(f"Saved {plot_round_robin(round_robin_dir, figures_dir / f'round_robin_metrics_q{quintile + 1}.png', quintile=quintile)}")
  for scenario in GameScenario:
    print(f"Saved {plot_price_tiers(round_robin_dir, figures_dir / f'price_tiers_{scenario.name.lower()}.png', scenario)}")
