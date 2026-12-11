"""Part A2 — Regular-expression compiler: regex -> NFA (Thompson's construction).

Grammar you must support (see spec.py for the surface syntax):

    union   := concat ('|' concat)*
    concat  := star+
    star    := atom '*'*
    atom    := LITERAL | CLASS | '(' union ')'
    CLASS   := '<letter>' | '<digit>'
    LITERAL := any non-operator char | backslash followed by any char
               (operators: | * ( ) and backslash; see spec.py for '<')

Design guidance:
  - Parse to an AST (or postfix) with correct precedence (* > concat > |).
  - Compile each AST node to an NFA fragment following Sipser's inductive
    construction (§1.3): one start state, one accept state per fragment.
  - Remember: postfix '*' in THIS spec means "one or more" (a+), so
    `a*` compiles as concat(a, closure(a)). Empty matches must be impossible.
"""

from __future__ import annotations

from dataclasses import dataclass

from .automata import EPS, NFA


class RegexSyntaxError(ValueError):
    """Raised for malformed regular expressions."""


@dataclass
class _Node:
    """Suggested AST node. You may use your own representation."""

    kind: str  # 'literal' | 'class' | 'union' | 'concat' | 'plus'
    value: str = ""
    children: list["_Node"] | None = None


def parse(regex: str) -> _Node:
    """Parse a regex string into an AST. Raise RegexSyntaxError on bad input."""
    if regex == "":
        raise RegexSyntaxError("empty regular expression")

    index = 0

    def parse_atom() -> _Node:
        nonlocal index
        if index >= len(regex):
            raise RegexSyntaxError("expected a regular-expression atom")

        ch = regex[index]
        if ch == "\\":
            index += 1
            if index >= len(regex):
                raise RegexSyntaxError("dangling escape")
            literal = regex[index]
            index += 1
            return _Node("literal", literal)

        if ch == "<":
            end = regex.find(">", index + 1)
            if end != -1:
                name = regex[index + 1:end]
                if name and all("A" <= c <= "Z" or "a" <= c <= "z" for c in name):
                    if name not in ("letter", "digit"):
                        raise RegexSyntaxError(f"unknown shorthand class <{name}>")
                    index = end + 1
                    return _Node("class", name)
            # A '<' that is not a letter-only shorthand is a literal.
            index += 1
            return _Node("literal", "<")

        if ch in ("*", ")", "|"):
            raise RegexSyntaxError(f"unexpected operator {ch!r}")
        if ch == "(":
            index += 1
            node = parse_union()
            if index >= len(regex) or regex[index] != ")":
                raise RegexSyntaxError("unbalanced parentheses: missing ')'")
            index += 1
            return node

        index += 1
        return _Node("literal", ch)

    def parse_star() -> _Node:
        nonlocal index
        node = parse_atom()
        while index < len(regex) and regex[index] == "*":
            index += 1
            node = _Node("plus", children=[node])
        return node

    def parse_concat() -> _Node:
        nonlocal index
        children = [parse_star()]
        while index < len(regex) and regex[index] not in ("|", ")"):
            children.append(parse_star())
        if len(children) == 1:
            return children[0]
        return _Node("concat", children=children)

    def parse_union() -> _Node:
        nonlocal index
        children = [parse_concat()]
        while index < len(regex) and regex[index] == "|":
            index += 1
            if index >= len(regex) or regex[index] in ("|", ")"):
                raise RegexSyntaxError("dangling union")
            children.append(parse_concat())
        if len(children) == 1:
            return children[0]
        return _Node("union", children=children)

    ast = parse_union()
    if index != len(regex):
        if regex[index] == ")":
            raise RegexSyntaxError("unbalanced parentheses: unexpected ')'")
        raise RegexSyntaxError(f"unexpected character {regex[index]!r}")
    return ast


def compile_regex(regex: str) -> NFA:
    """Compile a regex string to an NFA (see automata.NFA for the model).

    The returned NFA must accept exactly the (non-empty) language of the
    regex, have exactly one start state and one accept state, and use
    epsilon transitions as needed (automata.EPS).
    """
    ast = parse(regex)
    next_state = 0

    def new_state() -> int:
        nonlocal next_state
        state = next_state
        next_state += 1
        return state

    def add_transition(transitions: dict[int, dict[str, set[int]]],
                       source: int, symbol: str, target: int) -> None:
        transitions.setdefault(source, {}).setdefault(symbol, set()).add(target)

    def compile(node: _Node) -> tuple[NFA, int, int]:
        states: set[int] = set()
        alphabet: set[str] = set()
        transitions: dict[int, dict[str, set[int]]] = {}

        if node.kind == "literal":
            start = new_state()
            accept = new_state()
            states.update((start, accept))
            alphabet.add(node.value)
            add_transition(transitions, start, node.value, accept)
            return NFA(states, alphabet, transitions, start, {accept}), start, accept

        if node.kind == "class":
            start = new_state()
            accept = new_state()
            states.update((start, accept))
            if node.value == "letter":
                chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
            else:
                chars = "0123456789"
            alphabet.update(chars)
            for char in chars:
                add_transition(transitions, start, char, accept)
            return NFA(states, alphabet, transitions, start, {accept}), start, accept

        if node.kind in ("union", "concat"):
            child_results = [compile(child) for child in (node.children or [])]
            states.update(state for result, _, _ in child_results for state in result.states)
            alphabet.update(symbol for result, _, _ in child_results for symbol in result.alphabet)
            for result, _, _ in child_results:
                transitions.update({
                    state: {
                        symbol: set(targets)
                        for symbol, targets in edge_map.items()
                    }
                    for state, edge_map in result.transitions.items()
                })

            start = new_state()
            accept = new_state()
            states.update((start, accept))

            if node.kind == "concat":
                previous = start
                for _, child_start, child_accept in child_results:
                    add_transition(transitions, previous, EPS, child_start)
                    previous = child_accept
                add_transition(transitions, previous, EPS, accept)
            else:
                for _, child_start, _ in child_results:
                    add_transition(transitions, start, EPS, child_start)
                for _, _, child_accept in child_results:
                    add_transition(transitions, child_accept, EPS, accept)

            return NFA(states, alphabet, transitions, start, {accept}), start, accept

        if node.kind == "plus":
            child, child_start, child_accept = compile((node.children or [])[0])
            states = set(child.states)
            alphabet = set(child.alphabet)
            transitions = {
                state: {
                    symbol: set(targets)
                    for symbol, targets in edge_map.items()
                }
                for state, edge_map in child.transitions.items()
            }
            start = new_state()
            accept = new_state()
            states.update((start, accept))
            add_transition(transitions, start, EPS, child_start)
            add_transition(transitions, child_accept, EPS, accept)
            add_transition(transitions, child_accept, EPS, child_start)
            return NFA(states, alphabet, transitions, start, {accept}), start, accept

        raise RegexSyntaxError(f"unknown AST node kind: {node.kind}")

    nfa, start, accept = compile(ast)
    nfa.start = start
    nfa.accepts = {accept}
    return nfa
