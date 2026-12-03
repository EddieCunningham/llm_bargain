import argparse
import io
import os
import random
import re
import textwrap
import urllib.request
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import StrMethodFormatter
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def data_root() -> Path:
  """The directory named by LLM_BARGAIN_WS when it is set, otherwise the repository root."""
  workspace = os.environ.get("LLM_BARGAIN_WS")
  return Path(workspace) if workspace else PROJECT_ROOT


def load_amazon_items():
  raw = data_root() / "data/raw"
  amazon_files = sorted((raw / "AmazonPriceHistory/data/AmazonHistoryPrice").glob("*.json"))
  if not amazon_files:
    raise FileNotFoundError(
      f"No AmazonHistoryPrice files under {raw}. Place the dataset's JSON files in "
      "data/raw/AmazonPriceHistory/data/AmazonHistoryPrice, or set LLM_BARGAIN_WS to a directory that contains them."
    )
  amazon_df = pd.concat([pd.read_json(f) for f in amazon_files], ignore_index=True)
  return amazon_df


def load_craigslist_items():
  """
  Load the unique listings of CraigslistBargains, one row per listing, with the columns title,
  category, price, description, and image.

  The dataset files hold dialogues, and each dialogue appears once per promptsource template. Both
  sides of a dialogue see the same listing, so the first side's copy describes it. A listing can
  appear in several dialogues and in more than one split, so the rows carry no split.
  """
  raw = data_root() / "data/raw"
  split_files = {split: raw / "craigslist_bargains" / f"{split}.parquet" for split in ("train", "validation", "test")}
  missing = [path.name for path in split_files.values() if not path.exists()]
  if missing:
    raise FileNotFoundError(
      f"Missing CraigslistBargains files {missing} under {raw / 'craigslist_bargains'}. Place the dataset's parquet "
      "files there, or set LLM_BARGAIN_WS to a directory that contains them."
    )
  dialogues = pd.concat([pd.read_parquet(path, columns=["items"]) for path in split_files.values()], ignore_index=True)

  fields = {"title": "Title", "category": "Category", "price": "Price", "description": "Description", "image": "Images"}
  craigslist_df = pd.DataFrame({column: dialogues["items"].map(lambda listing: listing[key][0]) for column, key in fields.items()})
  craigslist_df["price"] = craigslist_df["price"].astype(float)
  return craigslist_df.drop_duplicates(ignore_index=True)


def fetch_image(url: str, timeout: float = 10.0) -> Image.Image:
  with urllib.request.urlopen(url, timeout=timeout) as response:
    return Image.open(io.BytesIO(response.read())).convert("RGB")


@dataclass(frozen=True)
class ListedItem:
  name: str
  description: str
  features: str
  image_url: str

  lowest_price: float # Lowest price sold in the past
  highest_price: float # Highest price sold in the past

  def display(self, image: Image.Image | None = None, show: bool = True, listed_price: float | None = None) -> plt.Figure:
    """Draw the photo above a price strip that shows the past price range.

    A listed_price, when given, is marked on the strip. The photo is downloaded from image_url unless
    an image is passed in. With show=True the figure goes to plt.show(), so the active matplotlib
    backend decides whether it opens a window or is saved.
    """
    if image is None:
      image = fetch_image(self.image_url)

    # The figure height follows the photo's aspect ratio so wide photos leave no blank band.
    # parse_math=False keeps matplotlib from reading text between two "$" signs as mathtext.
    width = 5.0
    image_height = width * image.height / image.width
    fig, (ax_image, ax_price) = plt.subplots(
      2, 1, figsize=(width, image_height + 1.8), height_ratios=[image_height, 1.0], layout="constrained"
    )
    ax_image.imshow(image)
    ax_image.set_axis_off()
    ax_image.set_title(textwrap.fill(self.name, width=55), fontsize=10, parse_math=False)

    low, high = self.lowest_price, self.highest_price
    ax_price.hlines(0, low, high, linewidth=10, color="tab:gray", alpha=0.4)
    left, right = low, high
    if listed_price is not None:
      ax_price.plot([listed_price], [0], marker="v", markersize=12, color="tab:red", linestyle="none")
      ax_price.annotate(
        f"listed ${listed_price:,.2f}", (listed_price, 0), xytext=(0, 12), textcoords="offset points",
        ha="center", color="tab:red", parse_math=False,
      )
      left, right = min(low, listed_price), max(high, listed_price)
    pad = 0.08 * (right - left) or 0.1 * right or 1.0
    ax_price.set_xlim(left - pad, right + pad)
    ax_price.set_ylim(-1, 1.5)
    ax_price.set_yticks([])
    ax_price.xaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    for side in ("left", "right", "top"):
      ax_price.spines[side].set_visible(False)
    ax_price.set_xlabel(f"Past price range ${low:,.2f} to ${high:,.2f}", parse_math=False)
    if show:
      plt.show()
    return fig

  def to_chat(self):
    overview = (
      f"Name: {self.name}\n"
      f"Description: {self.description}\n"
      f"Features: {self.features}\n"
      f"Lowest price sold at: {self.lowest_price}\n"
      f"Highest price sold at: {self.highest_price}\n"
    )
    return [dict(type="text", text=overview), dict(type="image", image=self.image_url)]


def _price_str_to_float(s):
  return float(re.sub(r"[$,]", "", s))


def _text(value) -> str:
  """A text field of a dataset record. pandas fills a missing field with nan, which becomes the empty string."""
  return "" if pd.isna(value) else value


def amazon_record_to_item(record: dict[str,str]) -> ListedItem:
  name = record["title"]
  description = _text(record["description"])
  features = _text(record["features"])
  image_url = _text(record["img"])
  lowest_price = _price_str_to_float(record["lowest_price"])
  highest_price = _price_str_to_float(record["highest_price"])
  return ListedItem(name, description, features, image_url, lowest_price, highest_price)


def craigslist_record_to_item(record: dict) -> ListedItem:
  """
  Turn a row of load_craigslist_items into an item. A Craigslist listing has only a posted price, so,
  as in Bergemann et al. (2026), the highest price is the posted price and the lowest is half of it.
  The listing has no feature list, and its image is a path inside the dataset rather than a URL.
  """
  name = record["title"]
  description = _text(record["description"])
  image_url = _text(record["image"])
  highest_price = float(record["price"])
  lowest_price = 0.5*highest_price
  return ListedItem(name, description, "", image_url, lowest_price, highest_price)


def record_to_item(record: dict) -> ListedItem:
  """
  Turn a row of get_item_dataset into its item. The row holds every ListedItem field, and its source
  and split columns are not part of the item.
  """
  return ListedItem(**{field.name: record[field.name] for field in fields(ListedItem)})


def load_some_item() -> ListedItem:
  amazon_df = load_amazon_items()
  record = amazon_df.iloc[[10]].to_dict("records")[0]
  item = amazon_record_to_item(record)
  return item


def get_item_dataset(
  random_seed: int = 0,
  train_fraction: float = 0.8,
  validation_fraction: float = 0.085,
  test_fraction: float = 0.115,
) -> pd.DataFrame:
  """
  List every Amazon and Craigslist item, one row per item, with the fields of ListedItem, the source
  ("amazon" or "craigslist"), and the split ("train", "validation", or "test").

  The Amazon items come first, then the Craigslist items, each in the order their loader returns them.
  The split shuffles all items together with random_seed and assigns the first train_fraction of the
  shuffled items to train, the next validation_fraction to validation, and the rest to test. The
  defaults are the 80/8.5/11.5 split of Bergemann et al. (2026).
  """
  if abs(train_fraction + validation_fraction + test_fraction - 1.0) > 1e-9:
    raise ValueError(f"The split fractions must sum to 1, but they sum to {train_fraction + validation_fraction + test_fraction}.")

  # Change. The raw Amazon records go through the Amazon parser.
  amazon_items = [amazon_record_to_item(record) for record in load_amazon_items().to_dict("records")]
  craigslist_items = [craigslist_record_to_item(record) for record in load_craigslist_items().to_dict("records")]
  item_df = pd.DataFrame(
    [asdict(item) for item in amazon_items + craigslist_items],
    columns=[f.name for f in fields(ListedItem)],
  )
  item_df["source"] = ["amazon"] * len(amazon_items) + ["craigslist"] * len(craigslist_items)

  n_items = len(item_df)
  n_train = round(n_items*train_fraction)
  n_validation = round(n_items*validation_fraction)
  split_of_rank = ["train"] * n_train + ["validation"] * n_validation + ["test"] * (n_items - n_train - n_validation)
  order = np.random.default_rng(random_seed).permutation(n_items)
  split = [None] * n_items
  for rank, row in enumerate(order):
    split[row] = split_of_rank[rank]
  item_df["split"] = split
  return item_df

def main(argv: list[str] | None = None):
  parser = argparse.ArgumentParser(description="Show an AmazonHistoryPrice product as a listing.")
  parser.add_argument("index", type=int, nargs="?", help="row of the dataset (random when omitted)")
  parser.add_argument("--listed-price", type=float, help="listing price (defaults to the Amazon list price)")
  parser.add_argument("--save", type=Path, help="write the figure to this file instead of opening a window")
  args = parser.parse_args(argv)

  items = load_amazon_items()
  index = args.index if args.index is not None else 0
  record = items.iloc[index].to_dict()
  listed_price = args.listed_price if args.listed_price is not None else _price_str_to_float(record["list_price"])
  # Change. The raw Amazon record goes through the Amazon parser.
  # item = record_to_item(record)
  item = amazon_record_to_item(record)
  print(f"[{index}] {item.name}")

  if args.save:
    item.display(show=False, listed_price=listed_price).savefig(args.save, dpi=150)
    print(f"Saved {args.save}")
  else:
    item.display(listed_price=listed_price)


if __name__ == "__main__":
  main()
