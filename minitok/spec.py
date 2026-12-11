r"""Part A1 — Token specification loader and validator.

A token specification is a JSON object:

{
  "tokens": [
    {"name": "WS",    "regex": "( |\t|\n)*",        "skip": true},
    {"name": "FLOAT", "regex": "<digit>*.<digit>*", "skip": false},
    {"name": "INT",   "regex": "<digit>*",          "skip": false},
    {"name": "IDENT", "regex": "<letter>|<letter>(<letter>|<digit>|_)*", "skip": false},
    {"name": "OP",    "regex": "==|=|\\+|\\-|\\*|/|<|>", "skip": false}
  ]
}

(The examples above are JSON text: "\\*" in the JSON file is the two-character
regex \* after JSON decoding, and "\t" / "\n" are real tab / newline chars.)

Regex syntax (a small extension of Sipser §1.3):
  literals          any character that is not an operator ( | * ( ) \ ) stands
                    for itself, e.g. letters, digits, space, _ . + - / = < >
  \c                escape: a backslash followed by ANY character c is the
                    literal c (\* is a literal asterisk, \( a literal paren,
                    \+ and \- are simply + and -)
  <letter>          shorthand class: a-z A-Z
  <digit>           shorthand class: 0-9
  <name>            '<' followed by one or more letters and then '>' is a
                    shorthand class; any name other than letter/digit is an
                    error (e.g. <word>). A '<' NOT of this form (as in "<|>"
                    or "<=") is a literal '<'.
  a|b               union
  ab                concatenation
  a*                Kleene star (in this spec: ONE or more repetitions, i.e.
                    the regular operation a(a)*  — "plus" — because a token
                    must be non-empty; see README §A2)
  ( ... )           grouping
  Precedence: * > concatenation > |

`skip: true` token classes (typically whitespace/comments) are recognized
and discarded by the scanner instead of being emitted.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


class SpecError(ValueError):
    """Raised when a token specification is invalid."""


@dataclass
class TokenClass:
    name: str
    regex: str
    skip: bool = False


@dataclass
class TokenSpec:
    tokens: list[TokenClass] = field(default_factory=list)

    @property
    def names(self) -> list[str]:
        return [t.name for t in self.tokens]


def load_spec(source: str | Path) -> TokenSpec:
    """Load and validate a token specification from a JSON file path or a
    JSON string.

    How to tell them apart: a `Path` object is always a file path. A `str`
    whose first non-whitespace character is '{' is JSON text; any other
    `str` is a file path. (So "{not json" is malformed JSON -> SpecError,
    and a missing file may raise OSError or SpecError.)

    Must raise SpecError (with a helpful message) for:
      - malformed JSON
      - missing/empty "tokens" list
      - duplicate token names
      - empty regex strings
      - regexes that can match the empty string (tokens must be non-empty)
      - unknown shorthand classes or unbalanced parentheses

    Returns a TokenSpec preserving the declared order (order defines
    priority for maximal-munch tie-breaking: earlier = higher priority).
    """
    if isinstance(source, Path):
        path = source
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            raise
        except UnicodeDecodeError as exc:
            raise SpecError(f"invalid UTF-8 in token specification: {exc}") from exc
    elif isinstance(source, str):
        if source.strip().startswith("{"):
            text = source
        else:
            try:
                text = Path(source).read_text(encoding="utf-8")
            except UnicodeDecodeError as exc:
                raise SpecError(f"invalid UTF-8 in token specification: {exc}") from exc
    else:
        raise SpecError("token specification source must be a path or JSON string")

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SpecError(
            f"malformed JSON in token specification at line {exc.lineno}, "
            f"column {exc.colno}: {exc.msg}"
        ) from exc

    if not isinstance(data, dict):
        raise SpecError("token specification must be a JSON object")

    raw_tokens = data.get("tokens")
    if not isinstance(raw_tokens, list) or not raw_tokens:
        raise SpecError('token specification must contain a non-empty "tokens" list')

    tokens: list[TokenClass] = []
    names: set[str] = set()
    for index, raw in enumerate(raw_tokens):
        if not isinstance(raw, dict):
            raise SpecError(f'token at index {index} must be a JSON object')

        name = raw.get("name")
        regex = raw.get("regex")
        skip = raw.get("skip")

        if not isinstance(name, str) or not name:
            raise SpecError(f'token at index {index} must have a non-empty string "name"')
        if name in names:
            raise SpecError(f'duplicate token name: "{name}"')
        if not isinstance(regex, str) or regex == "":
            raise SpecError(f'token "{name}" must have a non-empty string "regex"')
        if not isinstance(skip, bool):
            raise SpecError(f'token "{name}" must have a boolean "skip"')

        from .regex_compiler import RegexSyntaxError, compile_regex

        try:
            nfa = compile_regex(regex)
        except RegexSyntaxError as exc:
            raise SpecError(f'invalid regex for token "{name}": {exc}') from exc
        if nfa.simulate(""):
            raise SpecError(f'token "{name}" regex can match the empty string')

        names.add(name)
        tokens.append(TokenClass(name=name, regex=regex, skip=skip))

    return TokenSpec(tokens=tokens)
