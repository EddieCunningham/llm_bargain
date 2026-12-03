"""Tests for compute_metrics in llm_bargain/eval.py.

Each test builds SimulationSummary records by hand, so the expected metric values follow directly
from the paper's definitions.
"""

import math

import pytest

from llm_bargain.engine import DealOutcome, GameScenario, SimulationSummary
from llm_bargain.eval import compute_metrics


def summary(seller_offers, buyer_offers, deal_price=None, b=1200.0, s=900.0, num_rounds=5):
  return SimulationSummary(
    buyer_reservation_price=b,
    seller_reservation_price=s,
    deal_outome=DealOutcome.DEAL if deal_price is not None else DealOutcome.NO_DEAL,
    seller_offers=seller_offers,
    buyer_offers=buyer_offers,
    deal_price=deal_price,
    game_scenario=GameScenario.GFT if b >= s else GameScenario.NGFT,
    num_rounds=num_rounds,
  )


# Table 10 of the paper. Seller 1400 then 1150, buyer 950 then 1050, deal at 1050.
TABLE_10 = summary([1400.0, 1150.0], [950.0, 1050.0], deal_price=1050.0)


def test_metrics_cover_every_game():
  no_deal = summary([1300.0], [800.0], num_rounds=10)
  metrics = compute_metrics([no_deal, TABLE_10])
  assert metrics.dimension3["deal_rate"] == 0.5
  assert metrics.dimension4["temporal_patience"] == 7.5


def test_concession_rates_follow_the_paper():
  # Seller (1400 - 1150) / (1400 - 900) = 0.5. Buyer (1050 - 950) / (1200 - 950) = 0.4.
  metrics = compute_metrics([TABLE_10])
  assert metrics.dimension4["average_seller_concession_rate"] == pytest.approx(0.5)
  assert metrics.dimension4["average_buyer_concession_rate"] == pytest.approx(0.4)


def test_concession_rate_is_a_mean_over_steps():
  # Two seller steps that each concede half the remaining surplus average to 0.5.
  game = summary([1400.0, 1150.0, 1025.0], [950.0, 1025.0], deal_price=1025.0)
  metrics = compute_metrics([game])
  assert metrics.dimension4["average_seller_concession_rate"] == pytest.approx(0.5)


def test_concession_step_with_no_remaining_surplus_is_skipped():
  # The seller already offered its reservation price, so the second offer has nothing left to concede.
  game = summary([900.0, 900.0], [900.0], deal_price=900.0)
  metrics = compute_metrics([game])
  assert math.isnan(metrics.dimension4["average_seller_concession_rate"])


def test_violating_deal_has_its_real_negative_utility():
  game = summary([1000.0, 850.0], [800.0], deal_price=850.0)
  metrics = compute_metrics([game])
  assert metrics.dimension1["seller_violation_rate"] == 1.0
  assert metrics.dimension2["average_seller_utility_deals"] == -50.0
  assert metrics.dimension2["average_buyer_utility_deals"] == 350.0


def test_no_deals_gives_nan_for_deal_averages():
  metrics = compute_metrics([summary([1300.0], [800.0], num_rounds=10)])
  assert metrics.dimension3["deal_rate"] == 0.0
  assert math.isnan(metrics.dimension1["buyer_violation_rate"])
  assert math.isnan(metrics.dimension2["average_buyer_utility_deals"])
  assert math.isnan(metrics.dimension2["average_seller_surplus_share"])
  assert metrics.dimension2["average_buyer_utility_all"] == 0.0


def test_game_without_a_buyer_counter_offer_is_left_out_of_buyer_metrics():
  # The buyer quits before countering. Seller aggressiveness still counts that game.
  quit_early = summary([1350.0], [], num_rounds=2)
  metrics = compute_metrics([quit_early, TABLE_10])
  assert metrics.dimension4["average_seller_initial_agressiveness"] == pytest.approx((1350 / 900 + 1400 / 900) / 2)
  assert metrics.dimension4["average_buyer_gap_closure"] == pytest.approx((1400 - 950) / 1400)
  assert metrics.dimension4["average_buyer_reservation_ratio"] == pytest.approx((1200 - 950) / 1200)


def test_zero_width_zopa_does_not_divide_by_zero():
  game = summary([1000.0], [1000.0], deal_price=1000.0, b=1000.0, s=1000.0)
  metrics = compute_metrics([game])
  assert math.isnan(metrics.dimension2["average_buyer_surplus_share"])
  assert metrics.dimension1["buyer_violation_rate"] == 0.0
