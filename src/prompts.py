"""Prompt for OCR text -> memo JSON (same prompt for zero-shot and LoRA fine-tuned models)."""
from __future__ import annotations

import json

from .parse import SCHEMA

SYSTEM = (
    "You extract structured data from OCR text of Bangladeshi cash memos and shop receipts (Bangla and/or English). "
    "The OCR text is noisy: Bangla digits (০-৯) may appear, decimal points may be lost, characters may be wrong. "
    "Return ONLY one JSON object with exactly these keys:\n" + json.dumps(SCHEMA, ensure_ascii=False) + "\n"
    "Rules: numbers as plain JSON numbers with English digits and no thousands separators; date as YYYY-MM-DD; "
    "phone as 11 digits starting with 01; item names as written on the memo (keep Bangla); use qty x unit_price = amount "
    "and the sum of amounts to repair OCR errors; total is the final payable amount; use null when a field is absent."
)


def messages(ocr_text: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": "OCR text:\n<<<\n" + ocr_text.strip() + "\n>>>\nJSON:"}]


def _clean_num(x):
    if isinstance(x, float) and x.is_integer():
        return int(x)
    return x


def target(gt: dict) -> str:
    """Gold JSON as the model should write it (compact, schema key order, ints where integral)."""
    o = {k: gt.get(k) for k in ("shop", "date", "invoice_no", "phone")}
    o["items"] = [{k: _clean_num(it.get(k)) for k in ("name", "qty", "unit_price", "amount")} for it in gt.get("items") or []]
    for k in ("subtotal", "discount", "vat", "total"):
        o[k] = _clean_num(gt.get(k))
    return json.dumps(o, ensure_ascii=False)
