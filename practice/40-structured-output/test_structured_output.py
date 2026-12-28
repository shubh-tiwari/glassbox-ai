"""Run with `pytest` (checks starter.py) or `PRACTICE_IMPL=solution pytest`."""

import importlib
import json
import os
import random

import pytest

impl = importlib.import_module(os.environ.get("PRACTICE_IMPL", "starter"))
SIZES = ['"S"', '"M"', '"L"']
SYMBOLS = [chr(c) for c in range(32, 127)]
END = 0
VOCABULARY = ["", *SYMBOLS, '{"', '": "', '", "', '": ', ', "', '"}', "name", "size", "count", "steps", "Ana", "large", "null", "12", "48", "2}", 'L", "', "Sure! "]
TOKEN = {text: i for i, text in enumerate(VOCABULARY)}


def after(text, template=None):
    matcher = impl.Matcher(template or impl.order_template(SIZES, False))
    return matcher, impl.walk(matcher, matcher.start(), text)


@pytest.mark.parametrize(
    ("part", "written", "symbol", "result"),
    [
        (("text", "abc"), "a", "b", True),
        (("text", "abc"), "a", "c", False),
        (("text", "abc"), "abc", "d", False),
        (("choice", ["null", '"S"']), "", "n", True),
        (("choice", ["null", '"S"']), "n", "S", False),
        (("digits",), "", "7", True),
        (("digits",), "7", "²", False),
        (("string",), "An", "a", True),
        (("string",), "An", '"', False),
        (("string",), "An", "\\", False),
        (("string",), "An", "\n", False),
    ],
)
def test_extend(part, written, symbol, result):
    assert bool(impl.extend(part, written, symbol)) is result


@pytest.mark.parametrize(
    ("part", "written", "result"),
    [(("text", "ab"), "ab", True), (("text", "ab"), "a", False), (("choice", ["a", "b"]), "b", True), (("choice", ["ab"]), "a", False), (("digits",), "", False), (("digits",), "4", True), (("string",), "", False), (("string",), "x", True)],
)
def test_complete(part, written, result):
    assert bool(impl.complete(part, written)) is result


def test_a_good_answer_is_followed_to_the_end():
    text = '{"name": "Ana", "size": "L", "count": 12}'
    for cut in range(1, len(text)):
        matcher, state = after(text[:cut])
        assert state and not matcher.done(state), text[:cut]
    matcher, state = after(text)
    assert matcher.done(state)
    assert not matcher.step(state, " ")


@pytest.mark.parametrize("text", ["Sure", "{'", '{"name": ""', '{"name": "Ana", "size": "X', '{"name": "Ana", "size": "L", "count": "', '{"name": "Ana", "size": "L", "count": }', '{"name": "Ana"}'])
def test_a_bad_answer_has_no_way_on(text):
    assert not after(text)[1]


def test_choices_that_start_the_same_stay_open():
    matcher, state = after("a", [("choice", ["a", "ab"]), ("text", "bc")])
    state = matcher.step(state, "b")  # "ab", or "a" and the start of "bc"
    assert matcher.done(matcher.step(state, "c"))
    assert matcher.done(impl.walk(matcher, state, "bc"))


def test_tokens_may_cross_several_parts():
    matcher, state = after('{"name": "Ana", "size": "')
    allowed = impl.allowed_tokens(matcher, state, VOCABULARY, END)
    assert allowed == {TOKEN[t] for t in ["S", "M", "L", 'L", "']}
    matcher, state = after('{"name": "Ana", "size": "L", "count": ')
    assert impl.allowed_tokens(matcher, state, VOCABULARY, END) == {TOKEN[t] for t in [*"0123456789", "12", "48", "2}"]}


def test_the_end_is_allowed_only_when_complete():
    matcher, state = after('{"name": "Ana", "size": "L", "count": 2')
    assert END not in impl.allowed_tokens(matcher, state, VOCABULARY, END)
    assert impl.allowed_tokens(matcher, matcher.step(state, "}"), VOCABULARY, END) == {END}


def test_masked():
    assert impl.masked([0.5, 0.3, 0.1, 0.1], {1, 3}) == pytest.approx([0, 0.75, 0, 0.25])
    assert impl.masked([1.0, 0.0, 0.0], {1, 2}) == pytest.approx([0, 0.5, 0.5])


def test_doubt_disappears():
    # The model is 90% sure that it does not know the size. The rules turn the rest into a sure "M".
    matcher, state = after('{"name": "Ana", "size": "')
    chances = [0.0] * len(VOCABULARY)
    chances[TOKEN["u"]], chances[TOKEN["M"]] = 0.9, 0.1
    assert impl.masked(chances, impl.allowed_tokens(matcher, state, VOCABULARY, END))[TOKEN["M"]] == pytest.approx(1)


def test_forced_text():
    matcher, state = after("")
    assert impl.forced_text(matcher, state, SYMBOLS) == '{"name": "'
    matcher, state = after('{"name": "Ana"')
    assert impl.forced_text(matcher, state, SYMBOLS) == ', "size": "'
    matcher, state = after('{"name": "Ana"', impl.order_template([*SIZES, "null"], False))
    assert impl.forced_text(matcher, state, SYMBOLS) == ', "size": '
    matcher, state = after('{"name": "Ana", "size": "L", "count": 2}')
    assert impl.forced_text(matcher, state, SYMBOLS) == ""


@pytest.mark.parametrize("seed", range(10))
def test_even_a_random_model_writes_valid_json(seed):
    dice = random.Random(seed)
    # A model that likes to chat, and otherwise has no idea.
    chances = [dice.random() for _ in VOCABULARY]
    chances[TOKEN["Sure! "]] = 50
    chances[TOKEN['"']] = 9
    chances = [c / sum(chances) for c in chances]
    template = impl.order_template([*SIZES, "null"], True)
    choose = lambda p: dice.choices(range(len(p)), p)[0]  # noqa: E731
    text, complete = impl.generate(lambda _: chances, impl.Matcher(template), VOCABULARY, END, 2000, choose)
    assert complete
    middle = text[: text.rindex(" ") + 1] + str(int(text[text.rindex(" ") + 1 : -1])) + "}"  # 007 is no JSON number
    order = json.loads(middle)
    assert list(order) == ["steps", "name", "size", "count"]
    assert order["size"] in ["S", "M", "L", None]


def test_the_model_sees_what_was_written():
    seen = []

    def model(text):
        seen.append(text)
        return [1 / 3, 1 / 3, 1 / 3]

    first = lambda p: max(range(len(p)), key=lambda i: (p[i], -i))  # noqa: E731
    assert impl.generate(model, impl.Matcher([("text", "abba")]), ["", "ab", "ba"], 0, 9, first) == ("abba", True)
    assert seen == ["", "ab", "abba"]


def test_a_limit_can_still_cut_the_answer():
    first = lambda p: max(range(len(p)), key=lambda i: (p[i], -i))  # noqa: E731
    run = lambda n: impl.generate(lambda _: [0.5, 0.5], impl.Matcher([("text", "aaaa")]), ["", "a"], 0, n, first)  # noqa: E731
    assert run(3) == ("aaa", False)
    assert run(4) == ("aaaa", True)
    assert run(5) == ("aaaa", True)


def test_each_state_is_worked_out_once(monkeypatch):
    calls = []
    real = impl.allowed_tokens
    monkeypatch.setattr(impl, "allowed_tokens", lambda m, s, v, e: calls.append(s) or real(m, s, v, e))
    always_x = lambda p: 1 if p[1] else 0  # noqa: E731
    impl.generate(lambda _: [0.1, 0.9], impl.Matcher([("string",)]), ["", "x"], 0, 50, always_x)
    assert len(calls) == len(set(calls)) <= 3
