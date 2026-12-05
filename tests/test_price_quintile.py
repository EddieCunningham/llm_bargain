"""Tests for the price quintile split in llm_bargain/eval.py.

The settings are written to a temporary directory in the layout that run_negotiation.py saves, so
the tests need no data, network, or GPU. Figures are drawn with the Agg backend.
"""

import re

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from llm_bargain.engine import GameScenario
from llm_bargain.eval import (
  Regime, plot_price_tiers, plot_round_robin, price_quintile, price_quintile_edges, price_tier_metrics, round_robin_grids,
)
from test_regime import summary, write_setting

DEAL = summary(b=150.0, s=80.0, deal_price=120.0)
NO_DEAL = summary(b=150.0, s=80.0)
NO_GAINS_DEAL = summary(b=70.0, s=80.0, deal_price=75.0)


def write_catalog(root, seller, buyer, games_by_item):
  """
  Save ten items with market floors of 10 to 100 for one pairing. write_setting sets the ceiling to
  twice the floor, so the reference prices are 15 to 150. Item k plays games_by_item(k).
  """
  for k in range(10):
    write_setting(root, seller, buyer, item=k, lowest_price=10.0*(k + 1), summaries=games_by_item(k))


def test_edges_cut_the_items_into_five_equal_groups(tmp_path):
  write_catalog(tmp_path, "9B", "9B", lambda k: [DEAL])
  edges = price_quintile_edges(tmp_path)
  assert len(edges) == 6
  assert edges[0] == 15.0 and edges[-1] == 150.0
  quintiles = [price_quintile(15.0*(k + 1), edges) for k in range(10)]
  assert quintiles == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]


def test_an_item_counts_once_however_many_pairings_played_it(tmp_path):
  write_catalog(tmp_path, "9B", "9B", lambda k: [DEAL])
  edges = price_quintile_edges(tmp_path)
  # Three more pairings play only the cheapest item. The catalog still has ten items.
  for seller in ("0.8B", "2B", "4B"):
    write_setting(tmp_path, seller, "9B", item=0, lowest_price=10.0, summaries=[DEAL, DEAL, DEAL])
  assert np.array_equal(price_quintile_edges(tmp_path), edges)


def test_a_price_on_a_cut_point_belongs_to_the_lower_quintile(tmp_path):
  edges = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
  assert price_quintile(20.0, edges) == 0
  assert price_quintile(20.01, edges) == 1
  assert price_quintile(10.0, edges) == 0
  assert price_quintile(60.0, edges) == 4


def test_grids_keep_only_the_games_on_items_of_the_requested_quintile(tmp_path):
  # The two cheapest items close a deal, and every other item ends without one.
  write_catalog(tmp_path, "9B", "2B", lambda k: [DEAL, DEAL] if k < 2 else [NO_DEAL, NO_DEAL])
  cell = (3, 1)

  pooled, _, pooled_counts, _ = round_robin_grids(tmp_path)
  assert pooled_counts[cell] == 20
  assert pooled["deal_rate"][cell] == pytest.approx(0.2)

  per_quintile = [round_robin_grids(tmp_path, quintile=q) for q in range(5)]
  assert [counts[cell] for _, _, counts, _ in per_quintile] == [4, 4, 4, 4, 4]
  assert [values["deal_rate"][cell] for values, _, _, _ in per_quintile] == [1.0, 0.0, 0.0, 0.0, 0.0]
  assert np.array_equal(sum(counts for _, _, counts, _ in per_quintile), pooled_counts)


def test_the_quintile_and_regime_filters_combine(tmp_path):
  # Every item plays one in-range game and one NGFT game.
  write_catalog(tmp_path, "4B", "4B", lambda k: [DEAL, NO_GAINS_DEAL])
  _, _, counts, _ = round_robin_grids(tmp_path, regime=Regime.NGFT, quintile=4)
  assert counts[2, 2] == 2
  assert counts.sum() == 2


def test_plot_names_the_quintile_and_its_price_range_in_the_title(tmp_path, monkeypatch):
  write_catalog(tmp_path, "9B", "9B", lambda k: [DEAL])
  titles = []
  monkeypatch.setattr(matplotlib.figure.Figure, "suptitle", lambda self, title, **kwargs: titles.append(title))

  plot_round_robin(tmp_path, tmp_path / "q5.png", quintile=4)
  assert "price quintile Q5" in titles[0]
  # The top quintile holds the items with reference prices 135 and 150, above the cut at 123.
  assert "$123" in titles[0] and "$150" in titles[0]
  assert "2 negotiations" in titles[0]

  plot_round_robin(tmp_path, tmp_path / "all.png")
  assert "quintile" not in titles[1]


def test_tier_metrics_group_games_by_the_model_in_each_role(tmp_path):
  # The 9B sells to the 2B and closes on the two cheapest items only. The 2B sells to the 9B and
  # always closes.
  write_catalog(tmp_path, "9B", "2B", lambda k: [DEAL] if k < 2 else [NO_DEAL])
  write_catalog(tmp_path, "2B", "9B", lambda k: [DEAL])
  tiers = price_tier_metrics(tmp_path)

  assert [m.dimension3["deal_rate"] for m in tiers["seller"]["9B"]] == [1.0, 0.0, 0.0, 0.0, 0.0]
  assert [m.dimension3["deal_rate"] for m in tiers["buyer"]["2B"]] == [1.0, 0.0, 0.0, 0.0, 0.0]
  assert [m.dimension3["deal_rate"] for m in tiers["seller"]["2B"]] == [1.0]*5
  assert [m.counts["deal_rate"] for m in tiers["buyer"]["9B"]] == [2]*5
  # A model that played no games has no metrics for any quintile.
  assert tiers["seller"]["4B"] == [None]*5


def test_tier_metrics_keep_only_the_requested_game_scenario(tmp_path):
  write_catalog(tmp_path, "9B", "9B", lambda k: [DEAL, NO_GAINS_DEAL, NO_GAINS_DEAL])
  gft = price_tier_metrics(tmp_path)
  ngft = price_tier_metrics(tmp_path, GameScenario.NGFT)
  pooled = price_tier_metrics(tmp_path, None)
  assert [m.counts["deal_rate"] for m in gft["buyer"]["9B"]] == [2]*5
  assert [m.counts["deal_rate"] for m in ngft["buyer"]["9B"]] == [4]*5
  assert [m.counts["deal_rate"] for m in pooled["buyer"]["9B"]] == [6]*5
  # The NGFT deal at 75 is below the seller's 80, and it must not leak into the GFT tiers.
  assert [m.dimension1["seller_violation_rate"] for m in gft["seller"]["9B"]] == [0.0]*5
  assert [m.dimension1["seller_violation_rate"] for m in ngft["seller"]["9B"]] == [1.0]*5


def test_plot_price_tiers_saves_a_figure_that_names_the_scenario(tmp_path, monkeypatch):
  write_catalog(tmp_path, "9B", "2B", lambda k: [DEAL, NO_DEAL])
  titles = []
  monkeypatch.setattr(matplotlib.figure.Figure, "suptitle", lambda self, title, **kwargs: titles.append(title))
  out = plot_price_tiers(tmp_path, tmp_path / "figures" / "tiers.png")
  assert out.stat().st_size > 0
  assert titles[0].startswith("Gains from trade")


def unescaped_dollars(text):
  """The number of dollar signs that matplotlib would read as math delimiters."""
  return len(re.findall(r"(?<!\\)\$", text))


def test_dollar_signs_in_figure_text_are_escaped_so_prices_are_not_set_as_math(tmp_path, monkeypatch):
  # Two bare dollar signs in one label make matplotlib typeset the text between them as math.
  write_catalog(tmp_path, "9B", "9B", lambda k: [DEAL])
  titles, tick_labels = [], []
  monkeypatch.setattr(matplotlib.figure.Figure, "suptitle", lambda self, title, **kwargs: titles.append(title))
  original_set_xticks = matplotlib.axes.Axes.set_xticks

  def recording_set_xticks(self, ticks, labels=None, **kwargs):
    tick_labels.extend(labels or [])
    return original_set_xticks(self, ticks, labels, **kwargs)

  monkeypatch.setattr(matplotlib.axes.Axes, "set_xticks", recording_set_xticks)
  plot_round_robin(tmp_path, tmp_path / "q1.png", quintile=0)
  plot_price_tiers(tmp_path, tmp_path / "tiers.png")

  priced = [text for text in titles + tick_labels if "$" in text]
  assert len(priced) >= 1 + 5
  assert all(unescaped_dollars(text) == 0 for text in priced)
