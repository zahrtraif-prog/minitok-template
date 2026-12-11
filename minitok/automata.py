"""Parts A3/A4 — Finite automata models, determinization, and the scanner.

Data model (plain Python, no external deps):

  - An NFA is a set of states with transitions
        nfa.transitions[state][symbol] -> set of states
    symbol is a single character, or EPS (epsilon).
  - A DFA has a total transition function
        dfa.transitions[state][symbol] -> state
  - Accepting states of a tokenizer DFA are *labeled* with the token-class
    name they recognize (dfa.accepts[state] == "IDENT"), because one DFA
    serves the whole token specification.

The scanner performs MAXIMAL MUNCH (longest match wins) with PRIORITY
tie-breaking: among equally-long matches at the same position, the token
class declared earliest in the spec wins.
"""

from __future__ import annotations

from dataclasses import dataclass, field

EPS = ""  # epsilon-transition marker


class ScanError(ValueError):
    """Raised when no token class matches at the current input position.

    `position` is the 0-based character offset of the failure."""

    def __init__(self, message: str, position: int):
        super().__init__(message)
        self.position = position


@dataclass
class NFA:
    states: set[int] = field(default_factory=set)
    alphabet: set[str] = field(default_factory=set)  # excludes EPS
    transitions: dict[int, dict[str, set[int]]] = field(default_factory=dict)
    start: int = 0
    accepts: set[int] = field(default_factory=set)

    def simulate(self, s: str) -> bool:
        """True iff this NFA accepts string s (on-the-fly subset simulation
        with epsilon closures). Must handle epsilon cycles."""
        current = eps_closure(self, {self.start})
        for char in s:
            following: set[int] = set()
            for state in current:
                following.update(self.transitions.get(state, {}).get(char, set()))
            current = eps_closure(self, following)
            if not current:
                break
        return bool(current.intersection(self.accepts))


@dataclass
class DFA:
    states: set[int] = field(default_factory=set)
    alphabet: set[str] = field(default_factory=set)
    transitions: dict[int, dict[str, int]] = field(default_factory=dict)
    start: int = 0
    # tokenizer DFAs label accepting states with token-class names:
    accepts: dict[int, str] = field(default_factory=dict)

    def simulate(self, s: str) -> str | None:
        """Return the accepting label for s, or None if rejected/incomplete."""
        state = self.start
        for char in s:
            state = self.transitions.get(state, {}).get(char, -1)
            if state == -1:
                return None
        return self.accepts.get(state)


@dataclass
class Token:
    type: str
    lexeme: str
    position: int  # 0-based offset of the first character of the lexeme


def eps_closure(nfa: NFA, states: set[int]) -> set[int]:
    """Epsilon closure of a set of NFA states."""
    closure = set(states)
    pending = list(states)
    while pending:
        state = pending.pop()
        for target in nfa.transitions.get(state, {}).get(EPS, set()):
            if target not in closure:
                closure.add(target)
                pending.append(target)
    return closure


def determinize(nfa: NFA, label_of: dict[int, str], priority: list[str]) -> DFA:
    """Subset construction (Sipser §1.2) producing a tokenizer DFA.

    label_of: NFA accept state -> token-class name.
    priority: token-class names from highest to lowest priority; when a
    DFA state contains several labeled NFA accept states, keep the label
    with the highest priority (this implements tie-breaking).
    Transitions must be total over `nfa.alphabet` (use a dead state -1 or
    omit transitions to it consistently and document your choice).
    """
    subset_ids: dict[frozenset[int], int] = {}
    subset_states: list[frozenset[int]] = []
    pending: list[int] = []

    def get_subset(subset: set[int]) -> int:
        key = frozenset(subset)
        if key not in subset_ids:
            state_id = len(subset_states)
            subset_ids[key] = state_id
            subset_states.append(key)
            pending.append(state_id)
        return subset_ids[key]

    start_subset = eps_closure(nfa, {nfa.start})
    start_state = get_subset(start_subset)

    dfa = DFA(
        states=set(),
        alphabet=set(nfa.alphabet),
        transitions={},
        start=start_state,
        accepts={},
    )

    rank = {name: index for index, name in enumerate(priority)}

    while pending:
        state = pending.pop(0)
        subset = subset_states[state]
        dfa.states.add(state)

        labels = [label_of[nfa_state] for nfa_state in subset if nfa_state in label_of]
        if labels:
            dfa.accepts[state] = min(labels, key=lambda name: rank.get(name, len(rank)))

        dfa.transitions[state] = {}
        for symbol in nfa.alphabet:
            destinations: set[int] = set()
            for nfa_state in subset:
                destinations.update(
                    nfa.transitions.get(nfa_state, {}).get(symbol, set())
                )
            next_subset = eps_closure(nfa, destinations)
            if next_subset:
                dfa.transitions[state][symbol] = get_subset(next_subset)

    dead = -1
    dfa.states.add(dead)
    dfa.transitions[dead] = {symbol: dead for symbol in dfa.alphabet}
    for state in list(dfa.states):
        if state == dead:
            continue
        for symbol in dfa.alphabet:
            dfa.transitions[state].setdefault(symbol, dead)

    return dfa


def build_token_dfa(spec: "TokenSpec") -> DFA:
    """Compile every token class of the spec into one combined DFA.

    Steps: compile each class regex to an NFA (regex_compiler), union the
    NFAs with a new start state and epsilon edges, then determinize with
    per-class labels and spec-order priority.
    """
    from .regex_compiler import compile_regex

    combined_states: set[int] = set()
    combined_alphabet: set[str] = set()
    combined_transitions: dict[int, dict[str, set[int]]] = {}
    label_of: dict[int, str] = {}
    new_start = 0
    offset = 1

    combined_states.add(new_start)
    combined_transitions[new_start] = {EPS: set()}

    for token in spec.tokens:
        fragment = compile_regex(token.regex)
        state_map = {old: offset + old for old in fragment.states}
        combined_states.update(state_map.values())
        combined_alphabet.update(fragment.alphabet)
        combined_transitions[new_start][EPS].add(state_map[fragment.start])

        for old_state, edge_map in fragment.transitions.items():
            mapped_state = state_map[old_state]
            mapped_edges = combined_transitions.setdefault(mapped_state, {})
            for symbol, targets in edge_map.items():
                mapped_edges.setdefault(symbol, set()).update(
                    state_map[target] for target in targets
                )

        for old_accept in fragment.accepts:
            label_of[state_map[old_accept]] = token.name

        offset += len(fragment.states)

    combined = NFA(
        states=combined_states,
        alphabet=combined_alphabet,
        transitions=combined_transitions,
        start=new_start,
        accepts=set(label_of),
    )
    return determinize(
        combined,
        label_of=label_of,
        priority=spec.names,
    )


def scan(dfa: DFA, spec: "TokenSpec", text: str) -> list[Token]:
    """Tokenize `text` by repeated maximal munch from the DFA start state.

    At each position: walk the DFA as far as possible, remember the last
    accepting label seen and its length; emit that Token (longest match);
    if the class has skip=true, discard instead. On no match, raise
    ScanError with the failing position. Must handle end-of-input while
    inside a token (e.g. text ending in an identifier).
    """
    skip_names = {token.name for token in spec.tokens if token.skip}
    tokens: list[Token] = []
    position = 0

    while position < len(text):
        state = dfa.start
        last_label: str | None = None
        last_length = 0

        offset = 0
        while position + offset < len(text):
            char = text[position + offset]
            next_state = dfa.transitions.get(state, {}).get(char)
            if next_state is None or next_state == -1:
                break
            state = next_state
            offset += 1
            label = dfa.accepts.get(state)
            if label is not None:
                last_label = label
                last_length = offset

        if last_label is None:
            raise ScanError(f"no token at position {position}", position)

        lexeme = text[position:position + last_length]
        if last_label not in skip_names:
            tokens.append(Token(last_label, lexeme, position))
        position += last_length

    return tokens
