"""Detector for unsupported answers: features S1–S7, logistic regression, AUROC helpers.

The code is shared by the dev selection (scripts/step3_detector.py), freezing
(scripts/step3_freeze_detector.py) and the test application (scripts/step4_test.py), so all
three compute features the same way.
"""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

from . import research as R
from .cli import DOC_PROMPT, embed
from .generate import _index, _query_vecs
from .scoring import IN_CONTRACT_MIN, N, SHORT, ngrams, tokens

SIGNALS = ["S1", "S2", "S3", "S4", "S5", "S6", "S7"]
HEDGES = ["not", "no ", "does not", "do not", "not explicitly", "however", "may ", "could",
          "appears", "implied", "imply", "suggest", "interpret", "unclear", "does not specify"]
STOP = set("""a an the of to in on for by with from as at or and is are be been being was were
this that these those any all such its it their his her other than if then there which who whom
whose what when where how does do did has have had can could may might shall should will would
not no nor per under upon into out up down over including include includes incl etc e g i
contract agreement party parties counterparty one either each certain""".split())


def population(recs: list[dict]) -> list[dict]:
    """Answers that make a claim: valid "yes" replies."""
    return [r for r in recs if r["parsed"] and r["parsed"].get("present") == "yes"]


def _ng(toks):
    n = min(N if len(toks) >= SHORT else 2, len(toks))
    return n, ngrams(toks, n)


def compute_features(pop: list[dict]) -> list[dict]:
    L = {p["id"]: p for p in R.load_cuad()}
    vecs, chunks, rbf = _index()
    qv = _query_vecs()

    # S3: embed quotes (one light embedding pass)
    quotes = [r["parsed"].get("quote", "") for r in pop]
    qemb = np.zeros((len(pop), vecs.shape[1]), dtype=np.float32)
    nonempty = [i for i, q in enumerate(quotes) if q.strip()]
    for s in range(0, len(nonempty), 32):
        idx = nonempty[s:s + 32]
        qemb[idx] = embed([DOC_PROMPT.format("none", quotes[i]) for i in idx])

    feats = []
    for i, r in enumerate(pop):
        p = L[r["id"]]
        q = qv[r["clause"]]
        rows = rbf[p["file"]]
        sc_all = vecs[rows] @ q
        top = float((vecs[r["retrieved"]] @ q).max())
        qt = tokens(quotes[i])
        f = {"S1": -top, "S2": -(top - float(np.median(sc_all)))}
        f["S3"] = -float(qemb[i] @ q) if qt else 0.0
        kw = {w for w in tokens(r["clause"] + " " + p["question"].split("Details:", 1)[-1])
              if w not in STOP and len(w) > 2}
        f["S4"] = -(len(kw & set(qt)) / len(kw)) if kw else 0.0
        ans = " " + r["parsed"].get("answer", "").lower() + " "
        f["S5"] = float(any(h in ans for h in HEDGES))
        if qt:
            n, qn = _ng(qt)
            fracs = [len(qn & ngrams(tokens(chunks[c]["text"]), n)) / len(qn) for c in r["retrieved"]]
            ctx = set().union(*(ngrams(tokens(chunks[c]["text"]), n) for c in r["retrieved"]))
            f["S6"] = -(len(qn & ctx) / len(qn))
            best = int(np.argmax(fracs))
            f["S7"] = float(best + 1) if fracs[best] >= IN_CONTRACT_MIN else 6.0
        else:
            f["S6"], f["S7"] = 0.0, 6.0
        feats.append(f)
    return feats


def matrix(feats: list[dict]) -> np.ndarray:
    return np.array([[f[s] for s in SIGNALS] for f in feats])


def auroc(s, yy):
    s, yy = np.asarray(s, float), np.asarray(yy)
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ss = s[order]
    i = 0
    while i < len(s):  # average ranks for ties
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    npos, nneg = yy.sum(), len(yy) - yy.sum()
    return (ranks[yy == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def auroc_ci(s, y, groups, n_boot=2000):
    """AUROC with a 95% cluster-bootstrap CI over contracts."""
    s, y = np.asarray(s, float), np.asarray(y)
    g = defaultdict(list)
    for i, t in enumerate(groups):
        g[t].append(i)
    keys = list(g)
    rng = np.random.default_rng(0)
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([g[keys[k]] for k in rng.integers(0, len(keys), len(keys))])
        if 0 < y[idx].sum() < len(idx):
            vals.append(auroc(s[idx], y[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [float(auroc(s, y)), float(lo), float(hi)]


def fit_logreg_params(Xtr, ytr, C=1.0, iters=50):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    Z = np.hstack([np.ones((len(Xtr), 1)), (Xtr - mu) / sd])
    w = np.zeros(Z.shape[1])
    reg = np.eye(Z.shape[1]) / C
    reg[0, 0] = 0
    for _ in range(iters):  # Newton's method
        pr = 1 / (1 + np.exp(-Z @ w))
        g = Z.T @ (pr - ytr) + reg @ w
        H = Z.T @ (Z * (pr * (1 - pr))[:, None]) + reg
        w -= np.linalg.solve(H, g)
    return mu, sd, w


def predict(params, Xt):
    mu, sd, w = (np.asarray(params[k]) for k in ("mu", "sd", "w"))
    return 1 / (1 + np.exp(-(np.hstack([np.ones((len(Xt), 1)), (Xt - mu) / sd]) @ w)))


def fit_logreg(Xtr, ytr, C=1.0, iters=50):
    mu, sd, w = fit_logreg_params(Xtr, ytr, C, iters)
    return (lambda Xt: predict({"mu": mu, "sd": sd, "w": w}, Xt)), w


def load_frozen(path="results/detector_C.json") -> dict:
    return json.loads(open(path).read())
