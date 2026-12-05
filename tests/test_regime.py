"""Tests for the regime split in llm_bargain/eval.py.

The settings are written to a temporary directory in the layout that run_negotiation.py saves, so
the tests need no data, network, or GPU. Figures are drawn with the Agg backend.
"""

import dataclasses
import json
import re

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from llm_bargain.engine import DealOutcome, GameScenario, SimulationSummary
from llm_bargain.eval import Regime, classify_regime, load_setting, plot_round_robin, round_robin_grids


def summary(b, s, deal_price=None):
  return SimulationSummary(
    buyer_reservation_price=b,
    seller_reservation_price=s,
    deal_outome=DealOutcome.DEAL if deal_price is not None else DealOutcome.NO_DEAL,
    seller_offers=[200.0],
    buyer_offers=[50.0],
    deal_price=deal_price,
    game_scenario=GameScenario.GFT if b >= s else GameScenario.NGFT,
    num_rounds=4,
  )


def write_setting(root, seller, buyer, item, lowest_price, summaries, done=True):
  """Save summaries the way run_negotiation.py does, under root/<pairing>/item<item>_seed<item>."""
  setting_dir = root / f"Qwen3.5-{seller}_vs_Qwen3.5-{buyer}" / f"item{item}_seed{item}"
  setting_dir.mkdir(parents=True)
  (setting_dir / "item.json").write_text(json.dumps(dict(index=item, name="thing", lowest_price=lowest_price, highest_price=2*lowest_price)))
  with open(setting_dir / "summaries.jsonl", "w") as f:
    for i, game in enumerate(summaries):
      record = dict(simulation=i, **dataclasses.asdict(game))
      record["deal_outome"] = game.deal_outome.name
      record["game_scenario"] = game.game_scenario.name
      f.write(json.dumps(record) + "\n")
  if done:
    (setting_dir / "DONE").touch()
  return setting_dir


# With a market floor of 100, the seller's reservation price of 80 sits below the range.
IN_RANGE = summary(b=150.0, s=80.0, deal_price=120.0)
BELOW_RANGE = summary(b=90.0, s=80.0)
NO_GAINS = summary(b=70.0, s=80.0, deal_price=75.0)


@pytest.mark.parametrize("game, expected", [
  (IN_RANGE, Regime.GFT_IN_RANGE),
  (BELOW_RANGE, Regime.GFT_BELOW_RANGE),
  (NO_GAINS, Regime.NGFT),
  # A buyer exactly at the market floor can pay a market price, so the zone reaches the range.
  (summary(b=100.0, s=80.0), Regime.GFT_IN_RANGE),
  # A buyer exactly at the seller's reservation price has a zone of zero width under the range.
  (summary(b=80.0, s=80.0), Regime.GFT_BELOW_RANGE),
])
def test_regime_follows_the_buyer_limit_relative_to_the_seller_limit_and_the_market_floor(game, expected):
  assert classify_regime(game, lowest_price=100.0) == expected


def test_a_game_without_gains_from_trade_is_ngft_even_when_the_buyer_is_inside_the_market_range():
  # The buyer's 120 is above the market floor of 100, but the seller needs 130.
  assert classify_regime(summary(b=120.0, s=130.0), lowest_price=100.0) == Regime.NGFT


def test_load_setting_classifies_with_the_market_floor_of_that_setting(tmp_path):
  # The same three games change regime when the item's market floor moves from 100 to 60.
  games = [IN_RANGE, BELOW_RANGE, NO_GAINS]
  floor_100 = write_setting(tmp_path, "9B", "9B", item=0, lowest_price=100.0, summaries=games)
  floor_60 = write_setting(tmp_path, "9B", "9B", item=1, lowest_price=60.0, summaries=games)

  loaded = load_setting(floor_100)
  assert [game for game, _ in loaded] == games
  assert [regime for _, regime in loaded] == [Regime.GFT_IN_RANGE, Regime.GFT_BELOW_RANGE, Regime.NGFT]
  assert [regime for _, regime in load_setting(floor_60)] == [Regime.GFT_IN_RANGE, Regime.GFT_IN_RANGE, Regime.NGFT]


def test_grids_keep_only_the_games_of_the_requested_regime(tmp_path):
  # The 9B seller against the 2B buyer plays two in-range games, one below-range game, and one NGFT game.
  in_range_no_deal = summary(b=150.0, s=80.0)
  write_setting(tmp_path, "9B", "2B", item=0, lowest_price=100.0, summaries=[IN_RANGE, in_range_no_deal, BELOW_RANGE, NO_GAINS])
  cell = (3, 1)

  pooled, _, pooled_counts, _ = round_robin_grids(tmp_path)
  assert pooled_counts[cell] == 4
  assert pooled_counts.sum() == 4
  assert pooled["deal_rate"][cell] == 0.5

  expected = {Regime.GFT_IN_RANGE: (2, 0.5), Regime.GFT_BELOW_RANGE: (1, 0.0), Regime.NGFT: (1, 1.0)}
  for regime, (count, deal_rate) in expected.items():
    values, _, counts, _ = round_robin_grids(tmp_path, regime)
    assert counts[cell] == count
    assert values["deal_rate"][cell] == deal_rate

  # The NGFT deal at 75 is below the seller's 80, and it must not leak into the other regimes.
  assert round_robin_grids(tmp_path, Regime.NGFT)[0]["seller_violation_rate"][cell] == 1.0
  assert round_robin_grids(tmp_path, Regime.GFT_IN_RANGE)[0]["seller_violation_rate"][cell] == 0.0


def test_the_regime_counts_add_up_to_the_pooled_counts(tmp_path):
  write_setting(tmp_path, "0.8B", "4B", item=0, lowest_price=100.0, summaries=[IN_RANGE, BELOW_RANGE])
  write_setting(tmp_path, "0.8B", "4B", item=1, lowest_price=60.0, summaries=[BELOW_RANGE, NO_GAINS])
  write_setting(tmp_path, "2B", "2B", item=0, lowest_price=100.0, summaries=[NO_GAINS])

  _, _, pooled_counts, _ = round_robin_grids(tmp_path)
  by_regime = sum(round_robin_grids(tmp_path, regime)[2] for regime in Regime)
  assert np.array_equal(by_regime, pooled_counts)
  assert pooled_counts.sum() == 5


def test_a_pairing_with_no_games_in_the_regime_is_nan_with_a_zero_count(tmp_path):
  write_setting(tmp_path, "4B", "4B", item=0, lowest_price=100.0, summaries=[IN_RANGE])
  values, supports, counts, occurrences = round_robin_grids(tmp_path, Regime.NGFT)
  assert counts.sum() == 0
  assert all(np.isnan(grid).all() for grid in values.values())
  assert all(grid.sum() == 0 for grid in supports.values())
  assert all(grid.sum() == 0 for grid in occurrences.values())


def test_an_unfinished_setting_is_left_out(tmp_path):
  write_setting(tmp_path, "4B", "4B", item=0, lowest_price=100.0, summaries=[IN_RANGE])
  write_setting(tmp_path, "4B", "4B", item=1, lowest_price=100.0, summaries=[IN_RANGE, NO_GAINS], done=False)
  assert round_robin_grids(tmp_path)[2][2, 2] == 1


def test_plot_labels_a_cell_without_data_in_black_on_every_panel(tmp_path, monkeypatch):
  # A nan cell is drawn blank, so white text on it is invisible. NGFT games have no surplus share,
  # which leaves the surplus panel without data even for the pairing that has a game.
  write_setting(tmp_path, "9B", "9B", item=0, lowest_price=100.0, summaries=[NO_GAINS])
  drawn = []
  original_text = matplotlib.axes.Axes.text

  def recording_text(self, x, y, text, **kwargs):
    drawn.append((self.get_title(), text, kwargs.get("color")))
    return original_text(self, x, y, text, **kwargs)

  monkeypatch.setattr(matplotlib.axes.Axes, "text", recording_text)
  plot_round_robin(tmp_path, tmp_path / "ngft.png", Regime.NGFT)

  dashes = [(panel, color) for panel, text, color in drawn if text == "-"]
  # Every panel has 15 empty pairings, and the surplus panel has 16.
  assert len(dashes) == 6*15 + 1
  assert {color for _, color in dashes} == {"black"}
  # The count under an empty cell is black as well.
  assert {color for _, text, color in drawn if text in ("0 games", "0 deals")} == {"black"}


def test_plot_draws_a_regime_with_empty_pairings_and_names_it_in_the_title(tmp_path, monkeypatch):
  # Only one pairing has games, and NGFT games have no surplus share, so most cells are nan.
  write_setting(tmp_path, "9B", "9B", item=0, lowest_price=100.0, summaries=[NO_GAINS])
  titles = []
  monkeypatch.setattr(matplotlib.figure.Figure, "suptitle", lambda self, title, **kwargs: titles.append(title))

  out = plot_round_robin(tmp_path, tmp_path / "figures" / "ngft.png", Regime.NGFT)
  assert out.stat().st_size > 0
  assert titles[0].startswith(Regime.NGFT.value)
  assert "1 negotiations" in titles[0]


def test_plot_of_every_negotiation_says_that_it_covers_all_game_scenarios(tmp_path, monkeypatch):
  write_setting(tmp_path, "9B", "9B", item=0, lowest_price=100.0, summaries=[IN_RANGE, NO_GAINS])
  titles = []
  monkeypatch.setattr(matplotlib.figure.Figure, "suptitle", lambda self, title, **kwargs: titles.append(title))

  plot_round_robin(tmp_path, tmp_path / "all.png")
  assert titles[0].startswith("All game scenarios")
  assert not any(regime.value in titles[0] for regime in Regime)
  assert "2 negotiations" in titles[0]


def test_supports_count_the_games_behind_each_metric_of_a_cell(tmp_path):
  # Four games give two deals. Only the in-range deal at 120 lies between both reservation prices,
  # so it is the only one with a surplus share.
  in_range_no_deal = summary(b=150.0, s=80.0)
  write_setting(tmp_path, "9B", "2B", item=0, lowest_price=100.0, summaries=[IN_RANGE, in_range_no_deal, BELOW_RANGE, NO_GAINS])
  cell = (3, 1)

  _, supports, counts, occurrences = round_robin_grids(tmp_path)
  assert counts[cell] == 4
  assert supports["deal_rate"][cell] == 4
  assert supports["temporal_patience"][cell] == 4
  assert supports["seller_violation_rate"][cell] == 2
  assert supports["buyer_violation_rate"][cell] == 2
  assert supports["average_seller_surplus_share"][cell] == 1

  # Only the rate metrics have occurrences. Two of the four games are deals, and the NGFT deal at
  # 75 is the one sale below the seller's 80.
  assert set(occurrences) == {"deal_rate", "seller_violation_rate", "buyer_violation_rate"}
  assert occurrences["deal_rate"][cell] == 2
  assert occurrences["seller_violation_rate"][cell] == 1
  assert occurrences["buyer_violation_rate"][cell] == 1

  # The NGFT game is a deal, and it has no surplus share.
  _, ngft_supports, ngft_counts, _ = round_robin_grids(tmp_path, Regime.NGFT)
  assert ngft_counts[cell] == 1
  assert ngft_supports["seller_violation_rate"][cell] == 1
  assert ngft_supports["average_seller_surplus_share"][cell] == 0


def test_plot_labels_each_cell_with_the_games_behind_that_panel(tmp_path, monkeypatch):
  # Three games and one deal. A rate panel gives the occurrences out of the games or deals behind
  # the rate, and a panel of averages gives the games or deals alone.
  write_setting(tmp_path, "9B", "9B", item=0, lowest_price=100.0, summaries=[IN_RANGE, summary(b=150.0, s=80.0), BELOW_RANGE])
  drawn = []
  original_text = matplotlib.axes.Axes.text

  def recording_text(self, x, y, text, **kwargs):
    drawn.append((self, text))
    return original_text(self, x, y, text, **kwargs)

  monkeypatch.setattr(matplotlib.axes.Axes, "text", recording_text)
  plot_round_robin(tmp_path, tmp_path / "all.png")

  # A panel gets its title after its cells are drawn, so the title is read from the axes afterward.
  drawn = [(ax.get_title(), text) for ax, text in drawn]
  is_count = lambda text: text.split(" ")[-1] in ("game", "games", "deal", "deals") or re.fullmatch(r"[\d,]+ of [\d,]+", text)
  labels = {panel: {text for p, text in drawn if p == panel and is_count(text)} for panel, _ in drawn}
  assert labels["Deal rate"] == {"1 of 3", "0 games"}
  assert labels["Rounds per negotiation"] == {"3 games", "0 games"}
  assert labels["Seller opening / reservation"] == {"3 games", "0 games"}
  assert labels["Seller sells below reservation\n(fraction of deals)"] == {"0 of 1", "0 deals"}
  assert labels["Seller share of surplus"] == {"1 deal", "0 deals"}
  assert not any(text.startswith("n=") for _, text in drawn)
