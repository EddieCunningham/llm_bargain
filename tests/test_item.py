"""Tests for llm_bargain/item.py. They draw with the Agg backend and never touch the network."""

import matplotlib

matplotlib.use("Agg")

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from llm_bargain import item as item_module
from llm_bargain.item import ListedItem, _price_str_to_float, data_root, main, record_to_item, amazon_record_to_item, craigslist_record_to_item

PHOTO = Image.fromarray(np.full((40, 30, 3), 200, dtype=np.uint8))

RECORD = {
  "title": "Dyson Airwrap Multi-Styler Complete Long, Nickel/Copper",
  "description": "Curl, shape, smooth.",
  "features": "Coanda airflow",
  "img": "https://example.invalid/photo.jpg",
  "list_price": "$1,599.99",
  "lowest_price": "$509.99",
  "highest_price": "$1,123.50",
}


def make_item(low=100.0, high=200.0, name="Bike"):
  return ListedItem(name, "desc", "feat", "https://example.invalid/x.jpg", low, high)


def all_text(fig):
  ax_image, ax_price = fig.axes
  texts = [ax_image.get_title(), ax_price.get_xlabel()] + [t.get_text() for t in ax_price.texts]
  return "\n".join(texts)


def test_price_strings_with_commas_and_dollars():
  assert _price_str_to_float("$1,123.50") == 1123.5
  assert _price_str_to_float("$9.99") == 9.99


def test_amazon_record_to_item_parses_prices():
  item = amazon_record_to_item(RECORD)
  assert (item.lowest_price, item.highest_price) == (509.99, 1123.5)
  assert item.image_url == RECORD["img"]


def test_display_shows_name_listed_price_and_range():
  fig = make_item(low=129.24, high=254.99, name="Sony WH-1000XM5 Headphones").display(PHOTO, show=False, listed_price=220.0)
  text = all_text(fig)
  assert "Sony WH-1000XM5 Headphones" in text
  assert "listed $220.00" in text
  assert "$129.24 to $254.99" in text


def test_display_draws_dollar_signs_literally():
  # Matplotlib reads text between two "$" as mathtext, which deletes the signs and italicizes the middle.
  fig = make_item(low=499.99, high=999.99, name="Gift card $50 for $45").display(PHOTO, show=False, listed_price=999.99)
  ax_image, ax_price = fig.axes
  texts = [ax_image.title, ax_price.xaxis.label, *ax_price.texts]
  for text in texts:
    assert not text._preprocess_math(text.get_text())[1], text.get_text()


def test_display_keeps_a_listed_price_outside_the_range_in_view():
  ax_price = make_item(low=100.0, high=200.0).display(PHOTO, show=False, listed_price=260.0).axes[1]
  left, right = ax_price.get_xlim()
  assert left < 100.0 and right > 260.0


def test_display_without_a_listed_price_shows_only_the_range():
  fig = make_item(low=100.0, high=200.0).display(PHOTO, show=False)
  ax_price = fig.axes[1]
  assert "listed" not in all_text(fig)
  assert len(ax_price.lines) == 0
  left, right = ax_price.get_xlim()
  assert 90.0 < left < 100.0 and 200.0 < right < 210.0


def test_display_handles_a_zero_width_range():
  ax_price = make_item(low=50.0, high=50.0).display(PHOTO, show=False, listed_price=50.0).axes[1]
  left, right = ax_price.get_xlim()
  assert left < 50.0 < right


def test_display_wraps_long_names():
  fig = make_item(name="word " * 40).display(PHOTO, show=False)
  assert "\n" in fig.axes[0].get_title()


def test_data_root_prefers_the_workspace(monkeypatch, tmp_path):
  monkeypatch.setenv("LLM_BARGAIN_WS", str(tmp_path))
  assert data_root() == tmp_path
  monkeypatch.delenv("LLM_BARGAIN_WS")
  assert data_root() == item_module.PROJECT_ROOT


def test_main_saves_a_figure_with_the_list_price_by_default(monkeypatch, tmp_path, capsys):
  monkeypatch.setattr(item_module, "load_amazon_items", lambda: pd.DataFrame([RECORD]))
  monkeypatch.setattr(item_module, "fetch_image", lambda url: PHOTO)
  out = tmp_path / "item.png"

  main(["0", "--save", str(out)])

  assert out.stat().st_size > 0
  assert "[0] Dyson Airwrap" in capsys.readouterr().out


def test_main_uses_an_explicit_listed_price(monkeypatch, tmp_path):
  monkeypatch.setattr(item_module, "load_amazon_items", lambda: pd.DataFrame([RECORD]))
  monkeypatch.setattr(item_module, "fetch_image", lambda url: PHOTO)
  shown = {}
  original = ListedItem.display

  def spy(self, image=None, show=True, listed_price=None):
    shown["listed"] = listed_price
    return original(self, image, show, listed_price)

  monkeypatch.setattr(ListedItem, "display", spy)
  main(["0", "--listed-price", "650", "--save", str(tmp_path / "x.png")])
  assert shown["listed"] == 650.0


def test_display_shows_by_default_and_not_when_asked(monkeypatch):
  calls = []
  monkeypatch.setattr(item_module.plt, "show", lambda *a, **k: calls.append(1))
  make_item().display(PHOTO)
  assert calls == [1]
  make_item().display(PHOTO, show=False)
  assert calls == [1]


def test_main_without_save_shows_the_figure(monkeypatch):
  monkeypatch.setattr(item_module, "load_amazon_items", lambda: pd.DataFrame([RECORD]))
  monkeypatch.setattr(item_module, "fetch_image", lambda url: PHOTO)
  calls = []
  monkeypatch.setattr(item_module.plt, "show", lambda *a, **k: calls.append(1))
  main(["0"])
  assert calls == [1]


def test_load_amazon_items_explains_missing_data(monkeypatch, tmp_path):
  monkeypatch.setenv("LLM_BARGAIN_WS", str(tmp_path))
  with pytest.raises(FileNotFoundError, match="No AmazonHistoryPrice files"):
    item_module.load_amazon_items()


def test_amazon_record_to_item_turns_missing_text_into_empty_strings():
  # pandas fills a field that is absent from the JSON with the float nan, which json.dumps writes as invalid JSON.
  record = dict(RECORD, description=float("nan"), features=float("nan"), img=float("nan"))
  item = amazon_record_to_item(record)
  assert (item.description, item.features, item.image_url) == ("", "", "")
  json.dumps(dataclasses.asdict(item), allow_nan=False)


def craigslist_listing(title, price, image="x.jpg"):
  # Both sides of a dialogue see the same listing, so each field holds the same value twice.
  fields = dict(Title=title, Category="bike", Price=price, Description="A bike.", Images=image)
  return {key: [value, value] for key, value in fields.items()}


def test_load_craigslist_items_returns_each_listing_once(monkeypatch, tmp_path):
  monkeypatch.setenv("LLM_BARGAIN_WS", str(tmp_path))
  folder = tmp_path / "data/raw/craigslist_bargains"
  folder.mkdir(parents=True)
  # Every dialogue appears once per prompt template, and a listing can appear in several dialogues and splits.
  rows = {
    "train": [craigslist_listing("Schwinn", 150.0), craigslist_listing("Schwinn", 150.0), craigslist_listing("Trek", 300.0)],
    "validation": [craigslist_listing("Schwinn", 150.0)],
    "test": [craigslist_listing("Schwinn", 150.0, image="other.jpg"), craigslist_listing("Trek", 300.0)],
  }
  for split, listings in rows.items():
    pd.DataFrame({"items": listings, "template_name": "best deal"}).to_parquet(folder / f"{split}.parquet")

  df = item_module.load_craigslist_items()

  assert df.columns.tolist() == ["title", "category", "price", "description", "image"]
  assert df[["title", "price", "image"]].values.tolist() == [["Schwinn", 150.0, "x.jpg"], ["Trek", 300.0, "x.jpg"], ["Schwinn", 150.0, "other.jpg"]]
  assert df.index.tolist() == [0, 1, 2]


def test_load_craigslist_items_explains_missing_data(monkeypatch, tmp_path):
  monkeypatch.setenv("LLM_BARGAIN_WS", str(tmp_path))
  with pytest.raises(FileNotFoundError, match="CraigslistBargains"):
    item_module.load_craigslist_items()


def test_craigslist_record_to_item_uses_the_papers_price_range():
  # A Craigslist listing has only a posted price, so the paper sets the highest price to it and the lowest to half of it.
  record = dict(title="Schwinn mountain bike", category="bike", price=150.0, description="21 speeds.", image="bike/1.jpg")
  item = craigslist_record_to_item(record)
  assert item == ListedItem("Schwinn mountain bike", "21 speeds.", "", "bike/1.jpg", 75.0, 150.0)


def test_craigslist_record_to_item_reads_a_row_of_load_craigslist_items(monkeypatch, tmp_path):
  monkeypatch.setenv("LLM_BARGAIN_WS", str(tmp_path))
  folder = tmp_path / "data/raw/craigslist_bargains"
  folder.mkdir(parents=True)
  for split in ["train", "validation", "test"]:
    pd.DataFrame({"items": [craigslist_listing("Trek", 300.0)]}).to_parquet(folder / f"{split}.parquet")
  record = item_module.load_craigslist_items().iloc[0].to_dict()
  item = craigslist_record_to_item(record)
  assert (item.name, item.lowest_price, item.highest_price) == ("Trek", 150.0, 300.0)
  json.dumps(dataclasses.asdict(item), allow_nan=False)


def fake_catalog(monkeypatch, n_amazon, n_craigslist):
  amazon = pd.DataFrame([dict(RECORD, title=f"Amazon {i}") for i in range(n_amazon)])
  craigslist = pd.DataFrame([
    dict(title=f"Craigslist {i}", category="bike", price=100.0 + i, description="A bike.", image="bike/1.jpg")
    for i in range(n_craigslist)
  ])
  monkeypatch.setattr(item_module, "load_amazon_items", lambda: amazon)
  monkeypatch.setattr(item_module, "load_craigslist_items", lambda: craigslist)


def test_get_item_dataset_lists_every_item_with_its_source(monkeypatch):
  fake_catalog(monkeypatch, n_amazon=2, n_craigslist=3)
  df = item_module.get_item_dataset()

  assert df.columns.tolist() == [field.name for field in dataclasses.fields(ListedItem)] + ["source", "split"]
  assert df["source"].tolist() == ["amazon"] * 2 + ["craigslist"] * 3
  assert df["name"].tolist()[:3] == ["Amazon 0", "Amazon 1", "Craigslist 0"]
  assert (df.loc[0, "lowest_price"], df.loc[0, "highest_price"]) == (509.99, 1123.5)
  assert (df.loc[2, "lowest_price"], df.loc[2, "highest_price"]) == (50.0, 100.0)
  assert set(df["split"]) <= {"train", "validation", "test"}


def test_get_item_dataset_split_sizes_follow_the_fractions(monkeypatch):
  fake_catalog(monkeypatch, n_amazon=8, n_craigslist=12)
  df = item_module.get_item_dataset(train_fraction=0.5, validation_fraction=0.25, test_fraction=0.25)
  assert df["split"].value_counts().to_dict() == {"train": 10, "validation": 5, "test": 5}


def test_get_item_dataset_split_follows_the_seed(monkeypatch):
  fake_catalog(monkeypatch, n_amazon=20, n_craigslist=20)
  first = item_module.get_item_dataset(random_seed=1)["split"].tolist()
  assert item_module.get_item_dataset(random_seed=1)["split"].tolist() == first
  assert item_module.get_item_dataset(random_seed=2)["split"].tolist() != first


def test_get_item_dataset_rejects_fractions_that_do_not_sum_to_one(monkeypatch):
  fake_catalog(monkeypatch, n_amazon=2, n_craigslist=2)
  with pytest.raises(ValueError, match="sum to 1"):
    item_module.get_item_dataset(train_fraction=0.8, validation_fraction=0.1, test_fraction=0.2)


def test_record_to_item_turns_a_row_of_the_item_dataset_back_into_its_item(monkeypatch):
  fake_catalog(monkeypatch, n_amazon=1, n_craigslist=1)
  df = item_module.get_item_dataset()
  assert record_to_item(df.iloc[0].to_dict()) == amazon_record_to_item(RECORD | {"title": "Amazon 0"})
  assert record_to_item(df.iloc[1].to_dict()) == ListedItem("Craigslist 0", "A bike.", "", "bike/1.jpg", 50.0, 100.0)
