"""Constrained decoding: follow a template, find the tokens that fit, and write an answer that is always valid.

Fill in every TODO, then run pytest.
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
    # TODO 1. For text and choice: is written + symbol the start of an allowed text?
    #         str.isdigit also accepts signs such as "²". JSON does not.
    raise NotImplementedError("extend")


def complete(part, written):
    """Is this part finished with exactly this text?"""
    # TODO 2.
    raise NotImplementedError("complete")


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
        # TODO 3. For every place: stay in the part if the symbol extends it. And if the part is complete,
        #         the symbol may also be the first one of the next part.
        raise NotImplementedError("Matcher.step")


def walk(matcher, state, text):
    """The state after a whole text. It may cross several parts."""
    # TODO 4.
    raise NotImplementedError("walk")


def allowed_tokens(matcher, state, vocabulary, end):
    """The set of token numbers that may come next. vocabulary is a list of texts. vocabulary[end] ends the answer.

    A token fits if there is a way on after all of its symbols. The end fits only if the answer is complete.
    """
    # TODO 5. The end token has no symbols, so treat it on its own.
    raise NotImplementedError("allowed_tokens")


def masked(probabilities, allowed):
    """Set the chance of every token that is not allowed to 0, and scale the others so that they add up to 1.

    If the model gives all allowed tokens a chance of 0, they share it equally.
    """
    # TODO 6.
    raise NotImplementedError("masked")


def forced_text(matcher, state, symbols):
    """The text that must come next, because there is only one way to go on. "" if there is a choice.

    symbols: all symbols to try. Stop as soon as the answer may end, or when two symbols are possible.
    """
    # TODO 7.
    raise NotImplementedError("forced_text")


def generate(model, matcher, vocabulary, end, longest, choose):
    """Write an answer. Returns (text, True if it is complete).

    model(text) returns the chances of all tokens after this text. choose(chances) picks one token number.
    Write at most `longest` tokens. If that is not enough, the answer is not complete, unless it happens to end there.
    Allowed tokens depend only on the state, so work them out only once for each state.
    """
    # TODO 8. A dict from state to allowed tokens will do.
    raise NotImplementedError("generate")
