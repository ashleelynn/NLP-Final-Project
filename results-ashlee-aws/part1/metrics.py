"""Scoring for web page state prediction.

exact F1 follows the scoring function released with RLVR-World
(lang_wm/verl/verl/utils/reward_score/web_agent.py): the prediction and the
gold answer are split into three sections (New / Deleted / Updated items),
every non-empty line in a section is one item ("None" counts as an item), and
an item is correct only if the same line appears in the same section of the
gold answer. Precision, recall and F1 are computed per example and averaged.

ID-free F1 is our addition: the leading element id ("[1234] ") is removed from
every item before matching, because ids of newly added items never appear in
the input. Items that become identical are matched as multisets.

Balanced accuracy (our mentor's suggestion) replaces plain change-detection
accuracy: it is the mean of (a) the share of changing transitions the model
says change and (b) the share of unchanged transitions it says do not change.
"""
import re
from collections import Counter

SECTIONS = ("New items", "Deleted items", "Updated items")
_ID = re.compile(r"^\[\d+\]\s*")
NO_CHANGE = "New items:\nNone\n\nDeleted items:\nNone\n\nUpdated items:\nNone"


def answer_part(text):
    """Drop any reasoning written before the answer (used by the rationale runs)."""
    return str(text).split("</think>")[-1]


def parse(text):
    """Split an answer into its three sections. Returns {section: [lines]}."""
    out = {s: [] for s in SECTIONS}
    cur = None
    for line in answer_part(text).split("\n"):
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
    """Same, after stripping element ids. Multisets, so repeated labels each count once."""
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
    """True when the answer lists no changed item (an unparseable answer also counts as this)."""
    d = parse(text)
    return all(d[s] in ([], ["None"]) for s in SECTIONS)


def id_free_key(text):
    """Order-free, id-free form of an answer; used to ask whether an answer was seen in training."""
    d = parse(text)
    return "||".join(s + ":" + "|".join(sorted(_ID.sub("", x) for x in d[s])) for s in SECTIONS)


def score_all(preds, golds):
    """Average the per-example scores. Percentages; None where a score is undefined."""
    n = len(golds)
    if n == 0:
        return {"n": 0}
    ex = [exact_prf(p, g) for p, g in zip(preds, golds)]
    idf = [id_free_prf(p, g) for p, g in zip(preds, golds)]
    g_nc = [is_no_change(g) for g in golds]
    p_nc = [is_no_change(p) for p in preds]
    n_nc, n_ch = sum(g_nc), n - sum(g_nc)
    rec_ch = sum(1 for g, p in zip(g_nc, p_nc) if not g and not p) / n_ch if n_ch else None
    rec_nc = sum(1 for g, p in zip(g_nc, p_nc) if g and p) / n_nc if n_nc else None
    bal = (rec_ch + rec_nc) / 2 if rec_ch is not None and rec_nc is not None else None
    pct = lambda x: None if x is None else round(100 * x, 2)
    avg = lambda xs: round(100 * sum(xs) / n, 2)
    return {
        "n": n,
        "exact_precision": avg([e[0] for e in ex]),
        "exact_recall": avg([e[1] for e in ex]),
        "exact_f1": avg([e[2] for e in ex]),
        "id_free_precision": avg([e[0] for e in idf]),
        "id_free_recall": avg([e[1] for e in idf]),
        "id_free_f1": avg([e[2] for e in idf]),
        "balanced_acc": pct(bal),
        "recall_changing": pct(rec_ch),
        "recall_unchanged": pct(rec_nc),
        "change_detection_acc": avg([g == p for g, p in zip(g_nc, p_nc)]),
        "n_unchanged": n_nc,
    }


def n_items_bin(n):
    return "0" if n == 0 else "1-5" if n <= 5 else "6-20" if n <= 20 else "21+"


def breakdowns(rows, preds):
    """Scores for subgroups of the evaluation rows. Each row needs the fields set in run_model."""
    groups = {
        "target": lambda r: "located" if r["located"] else "fallback",
        "answer_length": lambda r: "long" if r["long_answer"] else "short",
        "action_type": lambda r: r["action_type"] if r["action_type"] in
            ("click", "type", "scroll", "hover", "goto", "go_back") else "other",
        "n_items": lambda r: n_items_bin(r["n_items"]),
        "site": lambda r: r["site"],
        "answer_seen_in_training": lambda r: "seen" if r["answer_seen"] else "unseen",
    }
    out = {}
    for name, fn in groups.items():
        keys = sorted({fn(r) for r in rows})
        out[name] = {k: score_all([p for p, r in zip(preds, rows) if fn(r) == k],
                                  [r["target"] for r in rows if fn(r) == k]) for k in keys}
    return out
