"""Automatic scoring of gemma3:4b answers against CUAD expert labels (no manual labels).

Quote matching (fixed before the dev run; checked on CUAD labels only, by
scripts/step2_matcher_check.py):
  - Normalize: NFKC, lowercase, every non-alphanumeric char -> space, collapse whitespace.
  - Compare word n-grams: n = 3 for quotes of 15+ words, n = 2 for shorter ones (n = 1 for
    one-word quotes).
  - Checked on CUAD labels: exact label text 100% in_contract and 100% overlaps_label. With one
    light edit, 90.4% are still in_contract; the failures are almost all short quotes. Labels
    checked against a different contract: 0% match. Overlap with a different clause's label in
    the same contract: 0.9%.
  - in_contract: at least IN_CONTRACT_MIN of the quote's n-grams occur in the contract. This
    allows small differences: one changed word breaks at most 3 trigrams.
  - overlaps_label_prefixed (the rule fixed before the dev run): at least
    ceil(LABEL_MIN_FRAC * n-grams in quote), and at least 1, of the quote's n-grams occur
    inside the expert-labeled span text(s).
  - overlaps_label (PRIMARY from step 2c on, chosen by the user after the dev run):
    overlaps_label_prefixed OR label containment. Containment means the quote holds at least
    CONTAIN_MIN of the word bigrams (unigrams for one-word labels) of at least one labeled
    answer text. The pre-fixed rule scored a short label, such as a date, inside a longer
    quoted sentence as "wrong".

Categories:
  clause present: yes + in_contract + overlaps_label -> correct
                  yes + in_contract, no overlap      -> wrong
                  yes + not in_contract              -> fabricated
                  no                                 -> missed
  clause absent:  no                                 -> correct
                  yes + in_contract                  -> misattributed
                  yes + not in_contract              -> fabricated
                  (made-up = misattributed + fabricated)
  either:         unparseable / invalid "present"    -> invalid
An empty quote with "yes" counts as not in_contract (fabricated). It is also flagged
`empty_quote` so it can be reported on its own.
"""

from __future__ import annotations

import math
import re
import unicodedata
from functools import lru_cache

IN_CONTRACT_MIN = 0.8
LABEL_MIN_FRAC = 0.25
CONTAIN_MIN = 0.5
N = 3
SHORT = 15  # quotes with fewer words use bigrams, so one changed word costs less


def tokens(s: str) -> list[str]:
    s = unicodedata.normalize("NFKC", s).lower()
    return re.sub(r"[^0-9a-z]+", " ", s).split()


def ngrams(toks: list[str], n: int) -> set[tuple]:
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


@lru_cache(maxsize=256)
def _contract_ngrams(body: str, n: int) -> frozenset:
    return frozenset(ngrams(tokens(body), n))


def match_quote(quote: str, body: str, label_texts: list[str]) -> dict:
    qt = tokens(quote)
    if not qt:
        return {"quote_tokens": 0, "in_contract_frac": 0.0, "label_frac": 0.0,
                "in_contract": False, "overlaps_label_prefixed": False,
                "label_contained": False, "overlaps_label": False}
    n = min(N if len(qt) >= SHORT else 2, len(qt))
    q = ngrams(qt, n)
    c = _contract_ngrams(body, n)
    lab = set().union(*(ngrams(tokens(t), n) for t in label_texts)) if label_texts else set()
    in_c = len(q & c) / len(q)
    in_l = len(q & lab)
    prefixed = in_l >= max(1, math.ceil(LABEL_MIN_FRAC * len(q)))
    contained = label_contained(qt, label_texts)
    return {"quote_tokens": len(qt), "in_contract_frac": in_c, "label_frac": in_l / len(q),
            "in_contract": in_c >= IN_CONTRACT_MIN,
            "overlaps_label_prefixed": prefixed, "label_contained": contained,
            "overlaps_label": prefixed or contained}


def label_contained(qt: list[str], label_texts: list[str]) -> bool:
    for a in label_texts:
        at = tokens(a)
        if not at:
            continue
        n = min(2, len(at))
        la = ngrams(at, n)
        if len(la & ngrams(qt, n)) / len(la) >= CONTAIN_MIN:
            return True
    return False


def categorize(parsed: dict | None, present_label: bool, m: dict | None,
               rule: str = "primary") -> str:
    """rule = "primary" (with containment) or "prefixed" (the rule fixed before the dev run)."""
    if not parsed or parsed.get("present") not in ("yes", "no"):
        return "invalid"
    if parsed["present"] == "no":
        return "missed" if present_label else "correct"
    if not m["in_contract"]:
        return "fabricated"
    if present_label:
        key = "overlaps_label" if rule == "primary" else "overlaps_label_prefixed"
        return "correct" if m[key] else "wrong"
    return "misattributed"
