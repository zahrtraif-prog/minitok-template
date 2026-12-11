"""BONUS — Byte-Pair Encoding from scratch (+2% course-total bonus).

Standard library ONLY in this module (tiktoken is for Part B comparisons,
not here). Implement:

  train_bpe(corpus: str, num_merges: int) -> list[tuple[str, str]]
      Learn `num_merges` merge rules from the corpus. Start from the
      character-level vocabulary; repeatedly merge the most frequent
      adjacent pair; record rules in order. Ties: deterministic (e.g.,
      lexicographically smallest pair first).

  encode(text: str, merges: list[tuple[str, str]]) -> list[str]
      Apply merge rules in training order to `text` (start from its
      character sequence) and return the final token list.

  decode(tokens: list[str]) -> str
      Inverse of encode (concatenation).

Autograded by tests/test_bpe_bonus.py. Keep the exact signatures above.
"""

from __future__ import annotations


def train_bpe(corpus: str, num_merges: int) -> list[tuple[str, str]]:
    if num_merges < 0:
        raise ValueError("num_merges must be non-negative")
    if not corpus or num_merges == 0:
        return []

    symbols = list(corpus)
    merges: list[tuple[str, str]] = []

    for _ in range(num_merges):
        counts: dict[tuple[str, str], int] = {}
        for left, right in zip(symbols, symbols[1:]):
            counts[(left, right)] = counts.get((left, right), 0) + 1
        if not counts:
            break

        pair = min(counts, key=lambda candidate: (-counts[candidate], candidate))
        merges.append(pair)

        merged: list[str] = []
        index = 0
        while index < len(symbols):
            if index + 1 < len(symbols) and (symbols[index], symbols[index + 1]) == pair:
                merged.append(symbols[index] + symbols[index + 1])
                index += 2
            else:
                merged.append(symbols[index])
                index += 1
        symbols = merged

    return merges


def encode(text: str, merges: list[tuple[str, str]]) -> list[str]:
    symbols = list(text)

    for left, right in merges:
        merged: list[str] = []
        index = 0
        while index < len(symbols):
            if index + 1 < len(symbols) and (symbols[index], symbols[index + 1]) == (left, right):
                merged.append(left + right)
                index += 2
            else:
                merged.append(symbols[index])
                index += 1
        symbols = merged

    return symbols


def decode(tokens: list[str]) -> str:
    return "".join(tokens)
