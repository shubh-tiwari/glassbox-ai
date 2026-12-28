"""Constrained decoding: follow a template, find the tokens that fit, and write an answer that is always valid.

Reference answer.
A template is a list of parts, written one after another. A part is one of these:
  ("text", s)         exactly this text
  ("choice", [...])   exactly one of these texts
  ("digits",)         one digit or more
  ("string",)         one symbol or more, but no quotation mark and no backslash
A state is a set of places (part number, what was written of that part). It is a set, because a number may
be finished or go on: after "4", both are possible.
"""



def order_template(sizes, steps):
    """The template of an order. sizes are JSON texts such as '"S"' or 'null'. steps: ask for the working first? Given."""
    first = [("text", '{"steps": "'), ("string",), ("text", '", "name": "')] if steps else [("text", '{"name": "')]
    return [*first, ("string",), ("text", '", "size": '), ("choice", sizes), ("text", ', "count": '), ("digits",), ("text", "}")]


def extend(part, written, symbol):
    """May `symbol` follow after `written` within this part? Returns True or False."""
    kind = part[0]
    if kind == "digits":
        return symbol in "0123456789"
    if kind == "string":
        return symbol >= " " and symbol not in '"\\'
    options = [part[1]] if kind == "text" else part[1]
    return any(option.startswith(written + symbol) for option in options)


def complete(part, written):
    """Is this part finished with exactly this text?"""
    kind = part[0]
    if kind in ("digits", "string"):
        return written != ""
    return written == part[1] if kind == "text" else written in part[1]


class Matcher:
    """Follows a template symbol by symbol. States are frozensets, so that they can be the keys of a dict. Given."""

    def __init__(self, template):
        self.template = template

    def start(self):
        return frozenset({(0, "")})

    def done(self, state):
        """May the answer end here?"""
        last = len(self.template) - 1
        return any(part == last and complete(self.template[part], written) for part, written in state)

    def step(self, state, symbol):
        """The state after one more symbol. An empty state means that no valid answer starts like this."""
        after = set()
        for part, written in state:
            if extend(self.template[part], written, symbol):
                # How a number or string began does not matter. Forgetting it keeps the number of states small.
                open_end = self.template[part][0] in ("digits", "string")
                after.add((part, symbol if open_end else written + symbol))
            if complete(self.template[part], written) and part + 1 < len(self.template) and extend(self.template[part + 1], "", symbol):
                after.add((part + 1, symbol))
        return frozenset(after)


def walk(matcher, state, text):
    """The state after a whole text. It may cross several parts."""
    for symbol in text:
        state = matcher.step(state, symbol)
    return state


def allowed_tokens(matcher, state, vocabulary, end):
    """The set of token numbers that may come next. vocabulary is a list of texts. vocabulary[end] ends the answer.

    A token fits if there is a way on after all of its symbols. The end fits only if the answer is complete.
    """
    fits = {i for i, text in enumerate(vocabulary) if i != end and walk(matcher, state, text)}
    return fits | {end} if matcher.done(state) else fits


def masked(probabilities, allowed):
    """Set the chance of every token that is not allowed to 0, and scale the others so that they add up to 1.

    If the model gives all allowed tokens a chance of 0, they share it equally.
    """
    kept = [p if i in allowed else 0.0 for i, p in enumerate(probabilities)]
    total = sum(kept)
    if total == 0:
        return [1 / len(allowed) if i in allowed else 0.0 for i in range(len(probabilities))]
    return [p / total for p in kept]


def forced_text(matcher, state, symbols):
    """The text that must come next, because there is only one way to go on. "" if there is a choice.

    symbols: all symbols to try. Stop as soon as the answer may end, or when two symbols are possible.
    """
    text = ""
    while not matcher.done(state):
        ways = [(s, after) for s in symbols if (after := matcher.step(state, s))]
        if len(ways) != 1:
            break
        text += ways[0][0]
        state = ways[0][1]
    return text


def generate(model, matcher, vocabulary, end, longest, choose):
    """Write an answer. Returns (text, True if it is complete).

    model(text) returns the chances of all tokens after this text. choose(chances) picks one token number.
    Write at most `longest` tokens. If that is not enough, the answer is not complete, unless it happens to end there.
    Allowed tokens depend only on the state, so work them out only once for each state.
    """
    text, state, known = "", matcher.start(), {}
    for _ in range(longest):
        if state not in known:
            known[state] = allowed_tokens(matcher, state, vocabulary, end)
        token = choose(masked(model(text), known[state]))
        if token == end:
            return text, True
        text += vocabulary[token]
        state = walk(matcher, state, vocabulary[token])
    return text, matcher.done(state)
