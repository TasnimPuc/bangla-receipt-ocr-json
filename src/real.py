"""Real receipts for out-of-domain testing: CORD v2 test split (Indonesian shop receipts in English, CC BY 4.0) and
your own memo photos (optional `<name>.json` labels next to each image; kept private, never published)."""
from __future__ import annotations

import io
import json
import logging
from pathlib import Path

import pandas as pd
from PIL import Image

from .parse import normalize

log = logging.getLogger(__name__)
IMG = (".jpg", ".jpeg", ".png", ".webp")


def _digits(x):
    s = "".join(ch for ch in str(x or "") if ch.isdigit())
    return float(s) if s else None


def cord_gold(gt_parse: dict) -> dict:
    """CORD amounts are whole Rupiah written with '.' or ',' separators -> digits only."""
    menu = gt_parse.get("menu") or []
    menu = [menu] if isinstance(menu, dict) else menu
    items = []
    for m in menu:
        if not isinstance(m, dict) or not m.get("nm"):
            continue
        nm = m["nm"] if isinstance(m["nm"], str) else " ".join(map(str, m["nm"]))
        items.append({"name": nm, "qty": _digits(m.get("cnt")), "unit_price": None, "amount": _digits(m.get("price"))})
    sub = gt_parse.get("sub_total") or {}
    tot = gt_parse.get("total") or {}
    sub = sub if isinstance(sub, dict) else {}
    tot = tot if isinstance(tot, dict) else {}
    g = {"items": items, "total": _digits(tot.get("total_price"))}
    for k, src in (("subtotal", "subtotal_price"), ("vat", "tax_price"), ("discount", "discount_price")):
        g[k] = _digits(sub.get(src))
    return g


def load_cord(cfg, out: Path) -> list[dict]:
    from huggingface_hub import hf_hub_download, list_repo_files
    files = [f for f in list_repo_files(cfg.cord_repo, repo_type="dataset") if f.endswith(".parquet") and "test" in f]
    d = Path(out) / "real" / "cord"
    d.mkdir(parents=True, exist_ok=True)
    recs = []
    for f in sorted(files):
        df = pd.read_parquet(hf_hub_download(cfg.cord_repo, f, repo_type="dataset", cache_dir=str(Path(out) / "hf")))
        for i, row in df.iterrows():
            if len(recs) >= cfg.cord_max:
                break
            p = d / f"cord_{len(recs):04d}.jpg"
            if not p.exists():
                im = row["image"]
                Image.open(io.BytesIO(im["bytes"] if isinstance(im, dict) else im)).convert("RGB").save(p, quality=92)
            gp = json.loads(row["ground_truth"]).get("gt_parse", {})
            recs.append(dict(id=p.stem, image=str(p), gt=cord_gold(gp), lang="en"))
    log.info("CORD v2 test receipts: %d", len(recs))
    return recs


def cord_pred_view(p: dict | None) -> dict | None:
    """Compare on CORD's terms: whole-number amounts (digits only), no date / shop / phone / invoice."""
    if p is None:
        return None
    q = dict(p)
    fix = lambda v: _digits(f"{v:.2f}".rstrip("0").rstrip(".")) if isinstance(v, float) else _digits(v)
    q["items"] = [{**it, "amount": fix(it["amount"]), "qty": fix(it["qty"])} for it in p.get("items") or []]
    for k in ("subtotal", "vat", "discount", "total"):
        q[k] = fix(p.get(k))
    return q


def load_own(cfg) -> list[dict]:
    recs = []
    for d in cfg.own_dirs:
        d = Path(d)
        if not d.exists():
            continue
        for p in sorted(x for x in d.rglob("*") if x.suffix.lower() in IMG):
            lab = p.with_suffix(".json")
            gt = normalize(json.loads(lab.read_text(encoding="utf-8"))) if lab.exists() else None
            recs.append(dict(id=f"own_{p.stem}", image=str(p), gt=gt, lang="bn"))
    if recs:
        log.info("own memo photos: %d (%d labelled)", len(recs), sum(r["gt"] is not None for r in recs))
    return recs
