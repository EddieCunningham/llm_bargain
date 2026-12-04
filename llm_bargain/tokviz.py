"""Save chat messages, the rendered string, and its tokens to one HTML page that links the three.

The page has a message column, a string column, and a token column. Selecting text in any column
highlights the corresponding spans in the other two. All alignment is computed here at save time
and stored in the page as JSON, so the page needs no tokenizer and no server.

  from llm_bargain import tokviz
  tokviz.save("item2.html", messages, text, input_ids, tokenizer, labels=labels)

This module imports only the standard library. It reaches the tokenizer through decode and
convert_ids_to_tokens, and it accepts ids as tensors, arrays, or lists.
"""

import difflib
import json
import re
import webbrowser
from pathlib import Path

VERSION = 1
VIEWER = Path(__file__).with_name("tokviz_viewer.html")
PLACEHOLDER = "__TOKVIZ_DATA__"
DATA_PATTERN = re.compile(r'<script id="tokviz-data" type="application/json">(.*?)</script>', re.DOTALL)

# A leaf at least this long is an anchor of the ordered search.
ANCHOR_LENGTH = 16
# A character split across this many tokens is treated as literal text and emitted as it stands.
MAX_PENDING_TOKENS = 8
# Message keys in the order that chat templates render them. Other keys keep their dict order.
KEY_ORDER = ["role", "reasoning_content", "reasoning", "thinking", "content", "tool_calls"]
ENVELOPE_TYPE = re.compile(r"tool_calls\[\d+\]\.type")


def save(path, messages, text, input_ids, tokenizer, labels=None, tools=None, name=None, append=False, show=False) -> Path:
  """Write one example to a self-contained HTML page and return the path of the page.

  text is the string that was tokenized, and input_ids are the ids that training sees. The ids
  are decoded and never tokenized again. labels marks the supervised tokens, with -100 for the
  ignored ones. tools adds the tool schemas to the message column. With append=True the example
  joins those already in the page. Otherwise the page holds this example alone. show=True opens
  the page in the default browser.
  """
  path = Path(path)
  if path.suffix.lower() not in (".html", ".htm"):
    path = path.with_name(path.name + ".html")
  examples = load(path) if append and path.exists() else []
  examples.append(build_example(messages, text, input_ids, tokenizer, labels=labels, tools=tools, name=name))
  _write(path, examples)
  if show:
    webbrowser.open(path.resolve().as_uri())
  return path


def load(path) -> list[dict]:
  """The examples stored in a page that save wrote."""
  found = DATA_PATTERN.search(Path(path).read_text(encoding="utf-8"))
  if found is None:
    raise ValueError(f"{path} holds no tokviz data")
  return json.loads(found.group(1))["examples"]


def rerender(path) -> Path:
  """Rewrite a saved page with the current viewer and the examples it already holds."""
  path = Path(path)
  _write(path, load(path))
  return path


def build_example(messages, text, input_ids, tokenizer, labels=None, tools=None, name=None) -> dict:
  """The JSON record of one example, with every alignment that the viewer needs."""
  ids = _as_int_list(input_ids, "input_ids")
  label_list = None
  if labels is not None:
    label_list = _as_int_list(labels, "labels")
    if len(label_list) != len(ids):
      raise ValueError(f"labels has {len(label_list)} entries and input_ids has {len(ids)}")
  pieces = decode_pieces(ids, tokenizer)
  starts, ends, mismatches = align_tokens(pieces, text)
  cards, fields = find_fields(messages, text, tools=tools)
  marked = set(getattr(tokenizer, "all_special_ids", None) or [])
  marked |= set(getattr(tokenizer, "added_tokens_decoder", None) or {})
  return {
    "name": name,
    "text": text,
    "ids": ids,
    "pieces": pieces,
    "vocab": [str(token) for token in tokenizer.convert_ids_to_tokens(ids)],
    "starts": starts,
    "ends": ends,
    "labels": label_list,
    "special": [index for index, token_id in enumerate(ids) if token_id in marked],
    "mismatches": mismatches,
    "cards": cards,
    "fields": fields,
  }


def decode_pieces(ids: list[int], tokenizer) -> list[str]:
  """The text that each token contributes, so that the pieces concatenate to the decoded sequence.

  Each token is decoded together with the tokens before it, which keeps spacing rules that depend
  on context. A token that ends partway through a character contributes the empty string, and
  the token that completes the character contributes all of it.
  """
  def decode(chunk):
    return tokenizer.decode(chunk, skip_special_tokens=False, clean_up_tokenization_spaces=False)

  pieces = []
  prefix_offset = 0
  read_offset = 0
  for index in range(len(ids)):
    prefix_text = decode(ids[prefix_offset:read_offset])
    new_text = decode(ids[prefix_offset:index + 1])
    complete = not new_text.endswith("�") or index + 1 - read_offset >= MAX_PENDING_TOKENS
    if len(new_text) > len(prefix_text) and complete:
      pieces.append(new_text[len(prefix_text):])
      prefix_offset = read_offset
      read_offset = index + 1
    else:
      pieces.append("")
  tail = decode(ids[prefix_offset:])[len(decode(ids[prefix_offset:read_offset])):]
  if tail:
    pieces[-1] += tail
  return pieces


def align_tokens(pieces: list[str], text: str) -> tuple[list[int], list[int], list[dict]]:
  """Character spans of the tokens in text, and the regions where the tokens and text disagree.

  The pieces concatenate to the decoded string. When that string equals text, the spans tile text
  exactly. Otherwise the two strings are diffed. Each disagreement is reported with its span in
  text, the decoded characters that stand there instead, and the tokens that produced them.
  """
  decoded = "".join(pieces)
  opcodes = _opcodes(decoded, text)

  def map_start(position):
    for tag, i1, i2, j1, j2 in opcodes:
      if i1 <= position < i2:
        return j1 + (position - i1 if tag == "equal" else 0)
    return len(text)

  def map_end(position):
    for tag, i1, i2, j1, j2 in opcodes:
      if i1 < position <= i2:
        return j1 + (position - i1) if tag == "equal" else j2
    return 0

  # Tokens that share one character, because its bytes are split among them, share one span.
  bounds = []
  offset = 0
  group_start = 0
  for index, piece in enumerate(pieces):
    if piece:
      bounds += [(offset, offset + len(piece))] * (index + 1 - group_start)
      offset += len(piece)
      group_start = index + 1
  bounds += [(offset, offset)] * (len(pieces) - group_start)

  starts, ends = [], []
  for lo, hi in bounds:
    start = map_start(lo)
    starts.append(start)
    ends.append(max(start, map_end(hi)) if hi > lo else start)

  mismatches = []
  for tag, i1, i2, j1, j2 in opcodes:
    if tag == "equal":
      continue
    touching = [index for index, (lo, hi) in enumerate(bounds) if lo < i2 and hi > i1]
    first = next((index for index, (lo, hi) in enumerate(bounds) if lo >= i1), len(pieces))
    mismatches.append({
      "start": j1,
      "end": j2,
      "decoded": decoded[i1:i2],
      "tok_start": touching[0] if touching else first,
      "tok_end": touching[-1] + 1 if touching else first,
    })
  return starts, ends, mismatches


def find_fields(messages, text: str, tools=None) -> tuple[list[dict], list[dict]]:
  """Locate every leaf value of the messages in text by an ordered search.

  Returns the cards of the message column and the fields that fill them. A field carries its
  display value, a status, and segments [v0, v1, t0, t1] that tie value[v0:v1] to text[t0:t1].
  A segment of equal lengths on both sides maps character for character. A segment of unequal
  lengths is one escaped character and maps as a unit.

  The search runs in two passes. Long leaves are anchors, and each is searched for after the end
  of the previous anchor, so a phrase repeated across turns lands in the correct turn. Each
  short leaf is then searched for only between its matched neighbors, which keeps a value such
  as a price from matching far away in a later turn. A leaf that the search cannot find has
  status "unmatched". A leaf that is empty or only whitespace has status "blank".

  The tools are searched separately from the messages, since templates differ in where they
  render the schemas. The search cannot tell a leaf that the template dropped from one whose
  text recurs later, and it links such a leaf to the later occurrence.
  """
  cards = []
  fields = []
  if tools is not None:
    cards.append({"title": "tools", "kind": "tools"})
    leaves = _leaves([_tool_schema(tool) for tool in tools], "")
    fields += _search(leaves, text, card=0)
  message_leaves = []
  for index, message in enumerate(messages):
    card = len(cards)
    cards.append({"title": f"#{index}", "kind": "message"})
    ordered = sorted(message, key=lambda key: KEY_ORDER.index(key) if key in KEY_ORDER else len(KEY_ORDER))
    for key in ordered:
      message_leaves += [(card, path, value) for path, value in _leaves(message[key], key)]
  start = len(fields)
  # A tool call carries "type": "function" as an envelope tag that templates never print.
  envelope = {index for index, (_, path, _) in enumerate(message_leaves) if ENVELOPE_TYPE.fullmatch(path)}
  fields += _search([(path, value) for _, path, value in message_leaves], text, card=None, skip=envelope)
  for field, (card, _, _) in zip(fields[start:], message_leaves):
    field["card"] = card
  return cards, fields


def _leaves(value, path: str) -> list[tuple[str, object]]:
  """Every leaf under value, in order, paired with its path such as tool_calls[0].function.name."""
  if isinstance(value, dict) and value:
    leaves = []
    for key, child in value.items():
      if key == "arguments" and isinstance(child, str):
        child = _parsed_arguments(child)
      leaves += _leaves(child, f"{path}.{key}" if path else str(key))
    return leaves
  if isinstance(value, (list, tuple)) and value:
    leaves = []
    for index, child in enumerate(value):
      leaves += _leaves(child, f"{path}[{index}]")
    return leaves
  return [(path, value)]


def _tool_schema(tool):
  """The JSON schema of a tool that is a schema dict, a JSON string, or a Python function.

  A function becomes the schema that apply_chat_template derives from it. That conversion needs
  transformers, which is imported only here. A tool of any other kind is returned as it stands.
  """
  if isinstance(tool, str):
    return _parsed_arguments(tool)
  if callable(tool):
    try:
      from transformers.utils.chat_template_utils import get_json_schema
    except ImportError:
      return repr(tool)
    return get_json_schema(tool)
  return tool


def _parsed_arguments(arguments: str):
  """Tool call arguments given as a JSON string, parsed so that each argument is its own leaf."""
  try:
    parsed = json.loads(arguments)
  except ValueError:
    return arguments
  return parsed if isinstance(parsed, dict) else arguments


def _candidates(value) -> list[tuple[str, str, int]]:
  """The ways a template may print a leaf, as (needle, display value, offset of needle in value).

  An offset of -1 marks a needle that is the JSON escaped form of the display value.
  """
  if isinstance(value, str):
    stripped = value.strip()
    lead = len(value) - len(value.lstrip())
    found = [(value, value, 0)]
    if stripped != value:
      found.append((stripped, value, lead))
    escaped = json.dumps(stripped, ensure_ascii=False)[1:-1]
    if escaped != stripped:
      found.append((escaped, value, -1))
    return found
  found = []
  for needle in (str(value), json.dumps(value, default=str)):
    if needle not in [seen for seen, _, _ in found]:
      found.append((needle, needle, 0))
  return found


def _escape_segments(value: str, lead: int, position: int) -> list[list[int]]:
  """Segments for a stripped value whose JSON escaped form sits in text at position."""
  segments = []
  stripped = value.strip()
  run_start = None
  cursor = position
  for index, character in enumerate(stripped):
    width = len(json.dumps(character, ensure_ascii=False)) - 2
    if width == 1:
      if run_start is None:
        run_start = (index, cursor)
    else:
      if run_start is not None:
        segments.append([lead + run_start[0], lead + index, run_start[1], cursor])
        run_start = None
      segments.append([lead + index, lead + index + 1, cursor, cursor + width])
    cursor += width
  if run_start is not None:
    segments.append([lead + run_start[0], lead + len(stripped), run_start[1], cursor])
  return segments


def _find(value, text: str, lo: int, hi: int):
  """The earliest candidate of value inside text[lo:hi], as (display value, segments), or None."""
  best = None
  for needle, display, offset in _candidates(value):
    if not needle:
      continue
    position = text.find(needle, lo, hi)
    if position >= 0 and (best is None or position < best[0]):
      best = (position, needle, display, offset)
  if best is None:
    return None
  position, needle, display, offset = best
  if offset >= 0:
    return display, [[offset, offset + len(needle), position, position + len(needle)]]
  lead = len(display) - len(display.lstrip())
  return display, _escape_segments(display, lead, position)


def _search(leaves: list[tuple[str, object]], text: str, card, skip: set[int] | frozenset[int] = frozenset()) -> list[dict]:
  """Run the two pass ordered search over leaves and return one field per leaf.

  The leaves whose indices are in skip are not searched for, and they get status "blank".
  """
  fields = []
  for index, (path, value) in enumerate(leaves):
    # Only a string, None, or an empty container can be blank. Zero and False are real values.
    blank = value is None or (isinstance(value, (str, dict, list, tuple)) and not (value.strip() if isinstance(value, str) else value))
    blank = blank or index in skip
    if isinstance(value, str):
      display = value
    elif blank and not value:
      display = json.dumps(value, default=str)
    else:
      display = _candidates(value)[0][1]
    fields.append({"card": card, "path": path, "value": display, "status": "blank" if blank else "unmatched", "segs": []})

  def is_anchor(value):
    return isinstance(value, str) and len(value.strip()) >= ANCHOR_LENGTH

  cursor = 0
  for field, (_, value) in zip(fields, leaves):
    if field["status"] == "blank" or not is_anchor(value):
      continue
    found = _find(value, text, cursor, len(text))
    if found is not None:
      field["value"], field["segs"] = found
      field["status"] = "matched"
      cursor = field["segs"][-1][3]

  # The start of the next matched anchor bounds the search for each short leaf.
  next_anchor = [len(text)] * len(fields)
  bound = len(text)
  for index in range(len(fields) - 1, -1, -1):
    next_anchor[index] = bound
    if fields[index]["status"] == "matched":
      bound = fields[index]["segs"][0][2]

  cursor = 0
  for index, (field, (_, value)) in enumerate(zip(fields, leaves)):
    if field["status"] == "unmatched" and not is_anchor(value):
      found = _find(value, text, cursor, next_anchor[index])
      if found is not None:
        field["value"], field["segs"] = found
        field["status"] = "matched"
    if field["status"] == "matched":
      cursor = field["segs"][-1][3]
  return fields


def _opcodes(decoded: str, text: str) -> list[tuple]:
  """Diff opcodes from decoded to text. The shared prefix and suffix skip the quadratic diff."""
  if decoded == text:
    return [("equal", 0, len(decoded), 0, len(text))] if text else []
  shortest = min(len(decoded), len(text))
  prefix = 0
  while prefix < shortest and decoded[prefix] == text[prefix]:
    prefix += 1
  suffix = 0
  while suffix < shortest - prefix and decoded[-1 - suffix] == text[-1 - suffix]:
    suffix += 1
  opcodes = []
  if prefix:
    opcodes.append(("equal", 0, prefix, 0, prefix))
  matcher = difflib.SequenceMatcher(None, decoded[prefix:len(decoded) - suffix], text[prefix:len(text) - suffix], autojunk=False)
  for tag, i1, i2, j1, j2 in matcher.get_opcodes():
    opcodes.append((tag, i1 + prefix, i2 + prefix, j1 + prefix, j2 + prefix))
  if suffix:
    opcodes.append(("equal", len(decoded) - suffix, len(decoded), len(text) - suffix, len(text)))
  return opcodes


def _as_int_list(values, what: str) -> list[int]:
  """A flat list of ints from a tensor, an array, or a sequence."""
  values = values.tolist() if hasattr(values, "tolist") else list(values)
  if any(isinstance(value, (list, tuple)) for value in values):
    raise ValueError(f"{what} must be one sequence of ids. Pass a single row of a batch.")
  return [int(value) for value in values]


def _write(path: Path, examples: list[dict]):
  """Inline the examples into the viewer page and write it to path."""
  template = VIEWER.read_text(encoding="utf-8")
  if template.count(PLACEHOLDER) != 1:
    raise RuntimeError(f"{VIEWER.name} must contain {PLACEHOLDER} exactly once")
  # Escaping "<" keeps a "</script>" inside the data from closing the JSON block.
  data = json.dumps({"version": VERSION, "examples": examples}).replace("<", "\\u003c")
  path.write_text(template.replace(PLACEHOLDER, data), encoding="utf-8")
