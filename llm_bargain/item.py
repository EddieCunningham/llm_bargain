import argparse
import io
import os
import random
import re
import textwrap
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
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


def record_to_item(record: dict[str,str]) -> ListedItem:
  name = record["title"]
  description = _text(record["description"])
  features = _text(record["features"])
  image_url = _text(record["img"])
  lowest_price = _price_str_to_float(record["lowest_price"])
  highest_price = _price_str_to_float(record["highest_price"])
  return ListedItem(name, description, features, image_url, lowest_price, highest_price)


def load_some_item() -> ListedItem:
  amazon_df = load_amazon_items()
  record = amazon_df.iloc[[10]].to_dict("records")[0]
  item = record_to_item(record)
  return item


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
  item = record_to_item(record)
  print(f"[{index}] {item.name}")

  if args.save:
    item.display(show=False, listed_price=listed_price).savefig(args.save, dpi=150)
    print(f"Saved {args.save}")
  else:
    item.display(listed_price=listed_price)


if __name__ == "__main__":
  main()
