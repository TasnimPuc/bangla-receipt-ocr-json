"""Field-level accuracy, line-item precision / recall / F1, document-level exact match, and OCR character error rate."""
from __future__ import annotations

import difflib

import numpy as np
import pandas as pd

from .parse import FIELDS, normalize, norm_digits


def _lev(a, b):
    try:
        from rapidfuzz.distance import Levenshtein
        return Levenshtein.distance(a, b)
    except ImportError:
        prev = list(range(len(b) + 1))
        for i, x in enumerate(a, 1):
            cur = [i]
            for j, y in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
            prev = cur
        return prev[-1]


def cer(hyp: str, ref: str) -> float:
    h, r = " ".join(norm_digits(hyp).split()), " ".join(norm_digits(ref).split())
    return _lev(h, r) / max(len(r), 1)


def sim(a, b) -> float:
    a, b = " ".join(str(a or "").lower().split()), " ".join(str(b or "").lower().split())
    return difflib.SequenceMatcher(None, a, b).ratio() if a or b else 1.0


def _eq_num(a, b):
    return (a is None and b is None) or (a is not None and b is not None and abs(a - b) < 0.011)


def field_ok(k, p, g) -> bool:
    if k == "shop":
        return (p is None and g is None) or (p is not None and g is not None and sim(p, g) >= 0.85)
    if k in ("subtotal", "discount", "vat", "total"):
        return _eq_num(p, g)
    return (p or None) == (g or None)


def match_items(pi, gi, name_sim=0.6):
    """Greedy one-to-one matching; an item is correct when the name is similar and qty + amount are equal."""
    used, tp = set(), 0
    for g in gi:
        best, bj = 0.0, None
        for j, p in enumerate(pi):
            if j in used:
                continue
            s = sim(p["name"], g["name"])
            if s >= name_sim and _eq_num(p["amount"], g["amount"]) and (g.get("qty") is None or _eq_num(p["qty"], g["qty"])) and s > best:
                best, bj = s, j
        if bj is not None:
            used.add(bj); tp += 1
    return tp, len(pi), len(gi)


def score_docs(preds: list, golds: list) -> tuple[dict, pd.DataFrame]:
    """preds: normalised dicts or None (invalid JSON); golds: dicts (keys absent from a gold dict are not scored)."""
    rows = []
    for p, g in zip(preds, golds):
        valid = p is not None
        p = p or normalize({})
        r = {"valid_json": valid}
        for k in FIELDS:
            if k in g:
                r[k] = field_ok(k, p.get(k), g.get(k))
        tp, np_, ng = match_items(p.get("items") or [], g.get("items") or [])
        r.update(item_tp=tp, item_pred=np_, item_gold=ng)
        keys = [k for k in FIELDS if k in g]
        r["doc_exact"] = all(r[k] for k in keys) and tp == np_ == ng
        rows.append(r)
    df = pd.DataFrame(rows)
    tp, pp, gg = df.item_tp.sum(), df.item_pred.sum(), df.item_gold.sum()
    prec, rec = tp / max(pp, 1), tp / max(gg, 1)
    summ = {"n": len(df), "valid_json": df.valid_json.mean()}
    for k in FIELDS:
        if k in df and df[k].notna().any():
            summ[k] = df[k].astype(float).mean()
    summ.update(item_precision=prec, item_recall=rec, item_f1=2 * prec * rec / max(prec + rec, 1e-9),
                doc_exact=df.doc_exact.mean())
    return summ, df


def ocr_cer_table(recs, texts) -> pd.DataFrame:
    c = [cer(t, r["text"]) for r, t in zip(recs, texts)]
    df = pd.DataFrame({"lang": [r["lang"] for r in recs], "bangla_digits": [r["bn_digits"] for r in recs],
                       "layout": [r["layout"] for r in recs], "cer": c})
    g = df.groupby(["lang", "bangla_digits", "layout"]).cer.agg(["count", "mean"]).reset_index()
    return pd.concat([g, pd.DataFrame([{"lang": "all", "bangla_digits": "", "layout": "", "count": len(df),
                                        "mean": float(np.mean(c))}])], ignore_index=True)
