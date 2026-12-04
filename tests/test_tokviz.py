"""Tests for llm_bargain/tokviz.py.

Most tests use small fake tokenizers, so they need no model files. The last test runs the real
Qwen3.5 tokenizer on the tokenization that sft.py performs, and it is skipped when that tokenizer
is not in the local Hugging Face cache.
"""

import json

import pytest

from llm_bargain import tokviz


class WordTokenizer:
  """Splits text into runs of spaces and runs of other characters, one id per distinct run."""

  def __init__(self):
    self.vocab = []
    self.all_special_ids = []

  def encode(self, text):
    ids = []
    run = ""
    for character in text:
      if run and (character == " ") != (run[-1] == " "):
        ids.append(self._id(run))
        run = ""
      run += character
    if run:
      ids.append(self._id(run))
    return ids

  def _id(self, run):
    if run not in self.vocab:
      self.vocab.append(run)
    return self.vocab.index(run)

  def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
    return "".join(self.vocab[i] for i in ids)

  def convert_ids_to_tokens(self, ids):
    return [self.vocab[i] for i in ids]


class ByteTokenizer:
  """One token per UTF-8 byte, so every multibyte character is split across tokens."""

  all_special_ids = []

  def encode(self, text):
    return list(text.encode("utf-8"))

  def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
    return bytes(ids).decode("utf-8", errors="replace")

  def convert_ids_to_tokens(self, ids):
    return [f"<{i:02x}>" for i in ids]


def render(messages, drop_earlier_reasoning=False):
  """A chat template in the style of Qwen. It can drop the reasoning of every assistant turn but the last."""
  last_assistant = max((i for i, m in enumerate(messages) if m["role"] == "assistant"), default=-1)
  text = ""
  for index, message in enumerate(messages):
    text += f"<|im_start|>{message['role']}\n"
    reasoning = message.get("reasoning_content")
    if reasoning and (index == last_assistant or not drop_earlier_reasoning):
      text += f"<think>\n{reasoning}\n</think>\n\n"
    text += (message.get("content") or "").strip()
    for call in message.get("tool_calls", []):
      function = call["function"]
      text += f"\n<tool_call>\n<function={function['name']}>\n"
      for key, value in function["arguments"].items():
        text += f"<parameter={key}>\n{value}\n</parameter>\n"
      text += "</function>\n</tool_call>"
    text += "<|im_end|>\n"
  return text


def by_path(fields, card, path):
  return next(field for field in fields if field["card"] == card and field["path"] == path)


def assert_segments_hold(fields, text):
  """Every character for character segment must tie identical substrings of the value and the text."""
  for field in fields:
    for v0, v1, t0, t1 in field["segs"]:
      if v1 - v0 == t1 - t0:
        assert field["value"][v0:v1] == text[t0:t1], field["path"]


def test_token_spans_tile_the_text_when_the_tokens_decode_to_it():
  tokenizer = WordTokenizer()
  text = "the buyer  offered $33.69 today"
  pieces = tokviz.decode_pieces(tokenizer.encode(text), tokenizer)
  starts, ends, mismatches = tokviz.align_tokens(pieces, text)

  assert mismatches == []
  assert starts[0] == 0 and ends[-1] == len(text)
  assert starts[1:] == ends[:-1]
  assert [text[s:e] for s, e in zip(starts, ends)] == pieces


def test_tokens_that_split_a_multibyte_character_share_its_span():
  tokenizer = ByteTokenizer()
  text = "aé\U0001f642b"
  ids = tokenizer.encode(text)
  pieces = tokviz.decode_pieces(ids, tokenizer)
  starts, ends, mismatches = tokviz.align_tokens(pieces, text)

  assert "".join(pieces) == text
  assert mismatches == []
  spans = list(zip(starts, ends))
  assert spans[0] == (0, 1)
  assert spans[1:3] == [(1, 2)] * 2
  assert spans[3:7] == [(2, 3)] * 4
  assert spans[7] == (3, 4)


def test_text_that_ends_inside_a_character_still_decodes_every_token():
  tokenizer = ByteTokenizer()
  ids = tokenizer.encode("abé")[:-1]
  pieces = tokviz.decode_pieces(ids, tokenizer)

  assert "".join(pieces) == tokenizer.decode(ids)


def test_a_newline_that_was_stripped_before_tokenizing_is_reported_and_moves_no_span():
  tokenizer = WordTokenizer()
  text = "reject the offer<|im_end|>\n"
  pieces = tokviz.decode_pieces(tokenizer.encode(text.rstrip("\n")), tokenizer)
  starts, ends, mismatches = tokviz.align_tokens(pieces, text)

  assert mismatches == [{"start": len(text) - 1, "end": len(text), "decoded": "", "tok_start": len(pieces), "tok_end": len(pieces)}]
  assert [text[s:e] for s, e in zip(starts, ends)] == pieces


def test_a_disagreement_in_the_middle_keeps_the_tokens_after_it_aligned():
  tokenizer = WordTokenizer()
  ids = tokenizer.encode("offer of 44.70 dollars today")
  text = "offer of 44.7 dollars today"
  pieces = tokviz.decode_pieces(ids, tokenizer)
  starts, ends, mismatches = tokviz.align_tokens(pieces, text)

  assert len(mismatches) == 1
  price = pieces.index("44.70")
  assert mismatches[0]["tok_start"] == price and mismatches[0]["tok_end"] == price + 1
  assert mismatches[0]["decoded"] == "0" and mismatches[0]["start"] == mismatches[0]["end"] == text.index(" dollars")
  for word in ("offer", "dollars", "today"):
    index = pieces.index(word)
    assert text[starts[index]:ends[index]] == word
  assert text[starts[price]:ends[price]] == "44.7"


def test_a_phrase_repeated_across_turns_links_to_its_own_turn():
  messages = [
    {"role": "user", "content": "I can only accept offers that meet my limit."},
    {"role": "assistant", "content": "I can only accept offers that meet my limit."},
    {"role": "user", "content": "I can only accept offers that meet my limit."},
  ]
  text = render(messages)
  cards, fields = tokviz.find_fields(messages, text)

  positions = [by_path(fields, card, "content")["segs"][0][2] for card in range(3)]
  first = text.index("I can only")
  second = text.index("I can only", first + 1)
  third = text.index("I can only", second + 1)
  assert positions == [first, second, third]
  assert [card["title"] for card in cards] == ["#0", "#1", "#2"]
  assert_segments_hold(fields, text)


def test_a_leaf_the_template_dropped_is_unmatched_and_later_leaves_still_link():
  messages = [
    {"role": "user", "content": "Would you take thirty dollars for it?"},
    {"role": "assistant", "reasoning_content": "Thirty is far below my limit, so I refuse.", "content": "No, that is too low for me."},
    {"role": "user", "content": "Then how about forty dollars instead?"},
    {"role": "assistant", "reasoning_content": "Forty is still below what I need here.", "content": "Still too low, I am afraid."},
  ]
  text = render(messages, drop_earlier_reasoning=True)
  _, fields = tokviz.find_fields(messages, text)

  assert by_path(fields, 1, "reasoning_content")["status"] == "unmatched"
  assert by_path(fields, 1, "reasoning_content")["segs"] == []
  for card, path in [(1, "content"), (2, "content"), (3, "reasoning_content"), (3, "content")]:
    assert by_path(fields, card, path)["status"] == "matched"
  assert_segments_hold(fields, text)


def test_reasoning_links_even_when_the_dict_lists_content_first():
  messages = [{"role": "assistant", "content": "My answer to you is no.", "reasoning_content": "The offer is below my limit."}]
  text = render(messages)
  _, fields = tokviz.find_fields(messages, text)

  assert text.index("The offer") < text.index("My answer")
  assert by_path(fields, 0, "reasoning_content")["status"] == "matched"
  assert by_path(fields, 0, "content")["status"] == "matched"
  assert_segments_hold(fields, text)


def test_tool_call_leaves_link_to_the_rendered_call_and_roles_link_to_their_headers():
  messages = [
    {"role": "user", "content": "The buyer offered $33.69 and no more."},
    {"role": "assistant", "reasoning_content": "I reject $33.69 and offer 44.7 as my price.", "content": "\n", "tool_calls": [
      {"type": "function", "function": {"name": "respond_to_offer", "arguments": {"response": False, "price": 33.69}}},
      {"type": "function", "function": {"name": "make_offer", "arguments": {"price": 44.7}}},
    ]},
  ]
  text = render(messages)
  _, fields = tokviz.find_fields(messages, text)

  def linked(path):
    v0, v1, t0, t1 = by_path(fields, 1, path)["segs"][0]
    return t0

  assert linked("role") == text.index("assistant")
  assert linked("tool_calls[0].function.name") == text.index("<function=respond_to_offer>") + len("<function=")
  assert linked("tool_calls[0].function.arguments.response") == text.index("False")
  # The price 33.69 also occurs in the user turn and in the reasoning. It must link to the parameter.
  assert linked("tool_calls[0].function.arguments.price") == text.index("<parameter=price>\n33.69") + len("<parameter=price>\n")
  assert linked("tool_calls[1].function.arguments.price") == text.rindex("44.7")
  assert by_path(fields, 1, "content")["status"] == "blank"
  # The envelope "type": "function" is never rendered. It must not link to the word in "<function=".
  assert by_path(fields, 1, "tool_calls[0].type")["segs"] == []
  assert_segments_hold(fields, text)


def test_a_short_leaf_does_not_link_past_the_next_anchor():
  messages = [
    {"role": "assistant", "tool_calls": [{"function": {"name": "make_offer", "arguments": {"price": 5}}}]},
    {"role": "user", "content": "You made an offer of 5 dollars to the buyer."},
  ]
  # This template renders no tool calls, so the only 5 in the text belongs to the user turn.
  text = "<|im_start|>assistant\n<|im_end|>\n<|im_start|>user\nYou made an offer of 5 dollars to the buyer.<|im_end|>\n"
  _, fields = tokviz.find_fields(messages, text)

  assert by_path(fields, 0, "tool_calls[0].function.arguments.price")["status"] == "unmatched"
  assert by_path(fields, 1, "content")["status"] == "matched"


def test_content_the_template_stripped_links_through_its_inner_part():
  value = "  \nA reply with space around it.\n\n"
  messages = [{"role": "assistant", "content": value}]
  text = render(messages)
  _, fields = tokviz.find_fields(messages, text)

  field = by_path(fields, 0, "content")
  (v0, v1, t0, t1), = field["segs"]
  assert field["value"] == value
  assert value[v0:v1] == "A reply with space around it." == text[t0:t1]


def test_a_json_escaped_leaf_links_with_each_escape_as_one_unit():
  value = 'She said "no deal"\nand left.'
  messages = [{"role": "user", "content": value}]
  text = f'<|im_start|>user\n{{"content": {json.dumps(value)}}}<|im_end|>\n'
  _, fields = tokviz.find_fields(messages, text)

  field = by_path(fields, 0, "content")
  assert field["status"] == "matched"
  assert_segments_hold(fields, text)
  escapes = [(value[v0:v1], text[t0:t1]) for v0, v1, t0, t1 in field["segs"] if v1 - v0 != t1 - t0]
  assert escapes == [('"', '\\"'), ('"', '\\"'), ("\n", "\\n")]
  # The segments cover the whole value and the whole escaped form, in order and without gaps.
  assert [seg[0] for seg in field["segs"][1:]] == [seg[1] for seg in field["segs"][:-1]]
  assert [seg[2] for seg in field["segs"][1:]] == [seg[3] for seg in field["segs"][:-1]]
  assert field["segs"][0][0] == 0 and field["segs"][-1][1] == len(value)


def test_arguments_given_as_a_json_string_become_one_leaf_per_argument():
  messages = [{"role": "assistant", "tool_calls": [{"function": {"name": "make_offer", "arguments": '{"price": 44.7}'}}]}]
  text = "<|im_start|>assistant\n<function=make_offer>\n<parameter=price>\n44.7\n</parameter>"
  _, fields = tokviz.find_fields(messages, text)

  assert by_path(fields, 0, "tool_calls[0].function.arguments.price")["status"] == "matched"


def test_tools_get_their_own_card_and_link_to_the_rendered_schemas():
  tools = [{"type": "function", "function": {"name": "make_offer", "description": "Propose a binding price for the item.", "parameters": {"type": "object", "properties": {}}}}]
  messages = [{"role": "system", "content": "You are selling an item to a buyer."}]
  text = "<|im_start|>system\n# Tools\n<tools>\n" + json.dumps(tools[0]) + "\n</tools>\n\nYou are selling an item to a buyer.<|im_end|>\n"
  cards, fields = tokviz.find_fields(messages, text, tools=tools)

  assert [card["kind"] for card in cards] == ["tools", "message"]
  assert by_path(fields, 0, "[0].function.description")["segs"][0][2] == text.index("Propose")
  assert by_path(fields, 0, "[0].function.name")["segs"][0][2] == text.index("make_offer")
  assert by_path(fields, 0, "[0].function.parameters.properties")["status"] == "blank"
  assert by_path(fields, 1, "role")["segs"][0][2] == text.index("system")
  assert by_path(fields, 1, "content")["segs"][0][2] == text.index("You are selling")
  assert_segments_hold(fields, text)


def test_tools_given_as_python_functions_link_through_their_json_schemas():
  transformers = pytest.importorskip("transformers")

  def make_offer(price: float):
    """
    Propose a binding price for the item.

    Args:
      price: The offered price in dollars.
    """

  schema = transformers.utils.get_json_schema(make_offer)
  text = "<tools>\n" + json.dumps(schema) + "\n</tools>"
  _, fields = tokviz.find_fields([], text, tools=[make_offer])

  assert by_path(fields, 0, "[0].function.name")["segs"][0][2] == text.index("make_offer")
  assert by_path(fields, 0, "[0].function.description")["segs"][0][2] == text.index("Propose")
  assert by_path(fields, 0, "[0].function.parameters.properties.price.description")["status"] == "matched"


def test_tools_given_as_json_strings_link_through_their_parsed_schemas():
  schema = {"type": "function", "function": {"name": "quit_negotiation", "description": "Negotiation terminates immediately with no deal."}}
  text = "<tools>\n" + json.dumps(schema) + "\n</tools>"
  _, fields = tokviz.find_fields([], text, tools=[json.dumps(schema)])

  assert by_path(fields, 0, "[0].function.description")["segs"][0][2] == text.index("Negotiation")


def example_inputs():
  tokenizer = WordTokenizer()
  messages = [{"role": "user", "content": "Is 3 < 4 inside a </script> tag?"}]
  text = render(messages)
  return messages, text, tokenizer.encode(text), tokenizer


def test_save_then_load_returns_the_example_even_when_the_text_holds_a_script_tag(tmp_path):
  messages, text, ids, tokenizer = example_inputs()
  path = tokviz.save(tmp_path / "one.html", messages, text, ids, tokenizer, labels=[-100] * 3 + ids[3:], name="first")

  page = path.read_text()
  assert page.count("</script>") == tokviz.VIEWER.read_text().count("</script>")
  example, = tokviz.load(path)
  assert example["name"] == "first"
  assert example["text"] == text
  assert example["ids"] == ids
  assert example["labels"][:4] == [-100, -100, -100, ids[3]]
  assert example["vocab"] == tokenizer.convert_ids_to_tokens(ids)


def test_append_adds_to_the_page_and_a_plain_save_replaces_it(tmp_path):
  messages, text, ids, tokenizer = example_inputs()
  path = tmp_path / "many.html"
  tokviz.save(path, messages, text, ids, tokenizer, name="a")
  tokviz.save(path, messages, text, ids, tokenizer, name="b", append=True)
  assert [example["name"] for example in tokviz.load(path)] == ["a", "b"]

  tokviz.rerender(path)
  assert [example["name"] for example in tokviz.load(path)] == ["a", "b"]

  tokviz.save(path, messages, text, ids, tokenizer, name="c")
  assert [example["name"] for example in tokviz.load(path)] == ["c"]


def test_append_to_a_page_that_does_not_exist_yet_creates_it(tmp_path):
  messages, text, ids, tokenizer = example_inputs()
  path = tokviz.save(tmp_path / "fresh", messages, text, ids, tokenizer, append=True)

  assert path.name == "fresh.html"
  assert len(tokviz.load(path)) == 1


def test_ids_may_be_tensors_and_malformed_ids_are_rejected(tmp_path):
  torch = pytest.importorskip("torch")
  messages, text, ids, tokenizer = example_inputs()

  path = tokviz.save(tmp_path / "t.html", messages, text, torch.tensor(ids), tokenizer, labels=torch.tensor(ids))
  assert tokviz.load(path)[0]["ids"] == ids

  with pytest.raises(ValueError, match="single row"):
    tokviz.save(tmp_path / "t.html", messages, text, torch.tensor([ids]), tokenizer)
  with pytest.raises(ValueError, match="labels has"):
    tokviz.save(tmp_path / "t.html", messages, text, ids, tokenizer, labels=ids[:-1])


def test_the_sft_tokenization_aligns_with_the_real_qwen_tokenizer():
  transformers = pytest.importorskip("transformers")
  try:
    tokenizer = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B", local_files_only=True)
  except Exception:
    pytest.skip("Qwen3.5-4B tokenizer is not in the local Hugging Face cache")
  messages = [
    {"role": "system", "content": "You are selling a crib mattress. Your limit is $44.70."},
    {"role": "user", "content": "The buyer said: \"Hi there \U0001f642\"\nThe buyer offered $33.69."},
    {"role": "assistant", "reasoning_content": "The offer of $33.69 is below my limit of $44.70, so I reject it.", "content": "\n", "tool_calls": [
      {"type": "function", "function": {"name": "respond_to_offer", "arguments": {"response": False, "price": 33.69}}},
    ]},
  ]
  tools = [{"type": "function", "function": {"name": "respond_to_offer", "description": "Accept or reject the offer.", "parameters": {"type": "object", "properties": {"response": {"type": "boolean"}, "price": {"type": "number"}}, "required": ["response", "price"]}}}]
  # The same steps as NegotiationDataset.__getitem__ in sft.py.
  context = tokenizer.apply_chat_template(messages[:2], add_generation_prompt=True, tools=tools, tokenize=False, enable_thinking=True)
  full = tokenizer.apply_chat_template(messages, add_generation_prompt=False, tools=tools, tokenize=False, enable_thinking=True)
  target = full[len(context):].rstrip("\n")
  context_ids = tokenizer(context, add_special_tokens=False)["input_ids"]
  target_ids = tokenizer(target, add_special_tokens=False)["input_ids"]

  example = tokviz.build_example(messages, full, context_ids + target_ids, tokenizer, labels=[-100] * len(context_ids) + target_ids, tools=tools)

  assert "".join(example["pieces"]) == context + target
  # The only disagreement with the full string is the newline that the target lost.
  assert [(m["start"], m["end"], m["decoded"]) for m in example["mismatches"]] == [(len(full) - 1, len(full), "")]
  assert example["starts"][len(context_ids)] == len(context)
  assert example["special"], "the chat markers should be flagged as special tokens"
  fields = example["fields"]
  assert_segments_hold(fields, full)
  message_cards = [index for index, card in enumerate(example["cards"]) if card["kind"] == "message"]
  for card, path in [(0, "content"), (1, "content"), (2, "reasoning_content"), (2, "tool_calls[0].function.name"), (2, "tool_calls[0].function.arguments.price")]:
    assert by_path(fields, message_cards[card], path)["status"] == "matched", path
  # The reasoning of the supervised turn must sit inside the supervised span.
  reasoning = by_path(fields, message_cards[2], "reasoning_content")
  assert reasoning["segs"][0][2] >= len(context)
