"""Memo JSON schema, number/date normalisation (Bangla digits and months), JSON extraction from LLM output, and the
rule-based parser baseline (regex + arithmetic consistency repair)."""
from __future__ import annotations

import json
import re
import unicodedata

SCHEMA = {"shop": "string|null", "date": "YYYY-MM-DD|null", "invoice_no": "string|null", "phone": "string|null",
          "items": [{"name": "string", "qty": "number", "unit_price": "number|null", "amount": "number"}],
          "subtotal": "number|null", "discount": "number|null", "vat": "number|null", "total": "number|null"}
FIELDS = ["shop", "date", "invoice_no", "phone", "subtotal", "discount", "vat", "total"]
BN2EN = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
MONTHS = {**{m: i for i, m in enumerate(["জানুয়ারি", "ফেব্রুয়ারি", "মার্চ", "এপ্রিল", "মে", "জুন", "জুলাই", "আগস্ট", "সেপ্টেম্বর",
                                         "অক্টোবর", "নভেম্বর", "ডিসেম্বর"], 1)},
          **{m.lower(): i for i, m in enumerate(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)}}
NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def norm_digits(s: str) -> str:
    return unicodedata.normalize("NFC", str(s)).translate(BN2EN)


def to_num(x):
    """'১,২৫০.৫০' / '1250.5' / 1250 / '৳ 75,000' -> float (None if no number)."""
    if x is None or isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    m = NUM.search(norm_digits(x))
    return float(m.group().replace(",", "")) if m else None


def norm_date(s):
    if not s:
        return None
    t = norm_digits(s).strip()
    m = re.search(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", t)
    if m:
        y, mo, d = map(int, m.groups())
    else:
        m = re.search(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})", t)
        if m:
            d, mo, y = map(int, m.groups())
        else:
            m = re.search(r"(\d{1,2})\s*([A-Za-z\u0980-\u09FF]+)[,\s]*(\d{2,4})", t)
            if not m:
                return None
            key = m.group(2).lower()
            mo = next((v for k, v in MONTHS.items() if key.startswith(k.lower()[:3]) or k.startswith(key[:3])), None)
            if mo is None:
                return None
            d, y = int(m.group(1)), int(m.group(3))
    y = y + 2000 if y < 100 else y
    if not (1 <= mo <= 12 and 1 <= d <= 31 and 1990 <= y <= 2100):
        return None
    return f"{y:04d}-{mo:02d}-{d:02d}"


def norm_phone(s):
    if not s:
        return None
    d = re.sub(r"\D", "", norm_digits(s))
    d = d[2:] if d.startswith("880") else d
    return d if len(d) == 11 and d.startswith("01") else (d or None)


def normalize(j) -> dict:
    """Coerce any parsed dict to the schema (numbers as float, ISO date, digits-only phone)."""
    j = j if isinstance(j, dict) else {}
    out = {"shop": (str(j.get("shop")).strip() or None) if j.get("shop") not in (None, "") else None,
           "date": norm_date(j.get("date")), "invoice_no": None, "phone": norm_phone(j.get("phone"))}
    inv = j.get("invoice_no")
    out["invoice_no"] = norm_digits(inv).strip().upper() if inv not in (None, "") else None
    items = []
    for it in j.get("items") or []:
        if isinstance(it, dict) and (it.get("name") or it.get("amount") is not None):
            items.append({"name": norm_digits(it.get("name") or "").strip(), "qty": to_num(it.get("qty")),
                          "unit_price": to_num(it.get("unit_price")), "amount": to_num(it.get("amount"))})
    out["items"] = items
    for k in ("subtotal", "discount", "vat", "total"):
        out[k] = to_num(j.get(k))
    return out


def extract_json(text: str):
    """First balanced {...} in model output (code fences, trailing commas tolerated). -> dict or None."""
    if not text:
        return None
    s = text.find("{")
    while s != -1:
        depth, instr, esc = 0, False, False
        for i in range(s, len(text)):
            ch = text[i]
            if instr:
                esc = (ch == "\\") and not esc
                if ch == '"' and not esc:
                    instr = False
                continue
            if ch == '"':
                instr = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    blob = re.sub(r",\s*([}\]])", r"\1", text[s:i + 1])
                    try:
                        return json.loads(blob)
                    except json.JSONDecodeError:
                        break
        s = text.find("{", s + 1)
    return None


# ------------------------------------------------------------------ rule-based baseline
KW_TOTAL = ["সর্বমোট", "নীট মোট", "নিট মোট", "grand total", "net total", "total payable", "net payable", "সর্বমোট টাকা"]
KW_SUB = ["উপমোট", "subtotal", "sub total", "sub-total"]
KW_PLAIN = ["মোট", "total"]
KW_DISC = ["ছাড়", "ডিসকাউন্ট", "discount", "less"]
KW_VAT = ["ভ্যাট", "মূসক", "vat", "tax"]
KW_DATE = ["তারিখ", "date"]
KW_INV = ["মেমো নং", "ক্রমিক নং", "ইনভয়েস নং", "রশিদ নং", "invoice no", "memo no", "bill no", "receipt no", "নং", "no"]


def _nums(line):
    return [float(x.replace(",", "")) for x in NUM.findall(norm_digits(line))]


def _fix(q, r, a):
    """OCR often drops the decimal point (443.25 -> 44325); repair using qty x rate = amount."""
    if q is None or r is None or a is None:
        return q, r, a
    if abs(q * r - a) < 0.01:
        return q, r, a
    for aa in (a, a / 100, a / 10):
        for rr in (r, r / 100, r / 10):
            for qq in (q, q / 100, q / 10):
                if abs(qq * rr - aa) < 0.01:
                    return qq, rr, aa
    return q, r, a


def rules(text: str) -> dict:
    lines = [l.strip() for l in norm_digits(text).splitlines() if l.strip()]
    low = [l.lower() for l in lines]
    out = {k: None for k in FIELDS}
    out["items"] = []
    for l in lines[:5]:                                      # shop: first mostly-letter line
        letters = sum(ch.isalpha() or unicodedata.category(ch).startswith("M") for ch in l)
        if len(l) >= 4 and letters / len(l) > 0.6 and not any(k in l.lower() for k in KW_DATE + ["memo", "মেমো"]):
            out["shop"] = l
            break
    m = re.search(r"01[3-9]\d{2}[-\s]?\d{6}", "\n".join(lines))
    out["phone"] = norm_phone(m.group()) if m else None
    for l in lines:
        if any(k in l.lower() for k in KW_DATE):
            out["date"] = norm_date(re.split(r"(?:তারিখ|[Dd]ate)\s*[:：]?", l)[-1])
            if out["date"]:
                break
    if not out["date"]:
        out["date"] = next((d for d in (norm_date(l) for l in lines) if d), None)
    for l in lines:
        m = re.search(r"(?:মেমো|ক্রমিক|ইনভয়েস|রশিদ|invoice|memo|bill|receipt)\s*(?:নং|no\.?)\s*[:：.]?\s*([A-Za-z0-9/\-]+)", l, re.I)
        if m:
            out["invoice_no"] = m.group(1).upper()
            break
    end = len(lines)
    has_grand = any(any(k in l for k in KW_TOTAL) for l in low)
    for i, l in enumerate(low):
        n = _nums(lines[i])
        if not n:
            continue
        v = n[-1]
        if any(k in l for k in KW_TOTAL):
            out["total"], end = v, min(end, i)
        elif any(k in l for k in KW_SUB):
            out["subtotal"], end = v, min(end, i)
        elif any(k in l for k in KW_DISC):
            out["discount"], end = v, min(end, i)
        elif any(k in l for k in KW_VAT):
            out["vat"], end = v, min(end, i)
        elif any(k in l for k in KW_PLAIN) and len(n) <= 2:
            if has_grand:
                out["subtotal"] = v
            else:
                out["total"] = v
            end = min(end, i)
    start = next((i + 1 for i, l in enumerate(low) if any(k in l for k in KW_DATE + ["description", "বিবরণ"])), 0)
    for i in range(start, end):
        l = lines[i]
        m = re.match(r"^(\d+(?:\.\d+)?)\s*[xX×*]\s*([\d,]+(?:\.\d+)?)\s+([\d,]+(?:\.\d+)?)$", l)
        if m and i > 0:                                      # thermal: name line, then "q x r  amount"
            q, r, a = _fix(*[float(g.replace(",", "")) for g in m.groups()])
            out["items"].append({"name": lines[i - 1], "qty": q, "unit_price": r, "amount": a})
            continue
        n = _nums(l)
        if len(n) >= 3:                                      # table: [sl] name qty [unit] rate amount
            body = NUM.sub(" ", l)
            name = " ".join(w for w in body.split() if len(w) > 1 and w.lower() not in
                            ("কেজি", "লিটার", "পিস", "প্যাকেট", "ডজন", "পাতা", "রিম", "গজ", "kg", "pcs", "pkt", "l", "dozen", "strip", "ream"))
            q, r, a = _fix(n[-3], n[-2], n[-1])
            if name:
                out["items"].append({"name": name.strip(" ()|"), "qty": q, "unit_price": r, "amount": a})
    if out["total"] is None and out["items"]:
        out["total"] = sum(i["amount"] for i in out["items"] if i["amount"] is not None)
    return normalize(out)
