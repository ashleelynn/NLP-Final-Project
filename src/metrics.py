"""Scoring for web page state prediction.

exact_f1 follows the scoring function released with RLVR-World
(lang_wm/verl/verl/utils/reward_score/web_agent.py): the prediction and the
gold answer are split into three sections (New / Deleted / Updated items),
every non-empty line in a section is one item ("None" counts as an item), and
an item is correct only if the same line appears in the same section of the
gold answer. Precision, recall and F1 are computed per example.

id_free_f1 is our addition: the leading element id ("[1234] ") is removed
from every item before matching, because ids of newly added items never
appear in the input.
"""
import re
from collections import Counter

SECTIONS = ("New items", "Deleted items", "Updated items")
_ID = re.compile(r"^\[\d+\]\s*")


def parse(text):
    """Split an answer into its three sections. Returns {section: [lines]}."""
    out = {s: [] for s in SECTIONS}
    cur = None
    for line in str(text).split("\n"):
        line = line.strip()
        if not line:
            continue
        hit = next((s for s in SECTIONS if line.startswith(s + ":")), None)
        if hit:
            cur = hit
        elif cur:
            out[cur].append(line)
    return out


def _prf(tp, n_pred, n_gold):
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def exact_prf(pred, gold):
    """Precision / recall / F1 exactly as in the RLVR-World scoring code."""
    P, G = parse(pred), parse(gold)
    tp = sum(len(set(P[s]) & set(G[s])) for s in SECTIONS)
    return _prf(tp, sum(len(set(P[s])) for s in SECTIONS), sum(len(set(G[s])) for s in SECTIONS))


def id_free_prf(pred, gold):
    """Same, after stripping element ids. Uses multisets so repeated labels count."""
    P, G = parse(pred), parse(gold)
    tp = n_p = n_g = 0
    for s in SECTIONS:
        cp = Counter(_ID.sub("", x) for x in P[s])
        cg = Counter(_ID.sub("", x) for x in G[s])
        tp += sum((cp & cg).values())
        n_p += sum(cp.values())
        n_g += sum(cg.values())
    return _prf(tp, n_p, n_g)


def is_no_change(text):
    d = parse(text)
    return all(d[s] in ([], ["None"]) for s in SECTIONS)


def score_all(preds, golds):
    """Average the per-example scores. Returns a dict of percentages."""
    n = len(golds)
    ex = [exact_prf(p, g) for p, g in zip(preds, golds)]
    idf = [id_free_prf(p, g) for p, g in zip(preds, golds)]
    det = [is_no_change(p) == is_no_change(g) for p, g in zip(preds, golds)]
    avg = lambda xs: round(100 * sum(xs) / max(n, 1), 2)
    return {
        "n": n,
        "exact_precision": avg([e[0] for e in ex]),
        "exact_recall": avg([e[1] for e in ex]),
        "exact_f1": avg([e[2] for e in ex]),
        "id_free_precision": avg([e[0] for e in idf]),
        "id_free_recall": avg([e[1] for e in idf]),
        "id_free_f1": avg([e[2] for e in idf]),
        "change_detection_acc": avg(det),
    }


NO_CHANGE = "New items:\nNone\n\nDeleted items:\nNone\n\nUpdated items:\nNone"
