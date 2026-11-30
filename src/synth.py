"""Synthetic Bangladeshi cash memos / receipts with exact ground-truth JSON.
Two layouts (A5 table memo, narrow thermal receipt), Bangla or English labels, Bangla or Latin digits, several
Bangla fonts (test fonts never seen in training), paper tint, rotation, blur, noise and JPEG artefacts."""
from __future__ import annotations

import io
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

BN_DIGITS = "০১২৩৪৫৬৭৮৯"
BN_MONTHS = ["জানুয়ারি", "ফেব্রুয়ারি", "মার্চ", "এপ্রিল", "মে", "জুন", "জুলাই", "আগস্ট", "সেপ্টেম্বর", "অক্টোবর", "নভেম্বর", "ডিসেম্বর"]
EN_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
SHOP_A = ["মেসার্স", "নিউ", "আল-আমিন", "মদিনা", "বিসমিল্লাহ", "রহমান", "ভাই ভাই", "মায়ের দোয়া", "সততা", "আদর্শ", "জননী",
          "হক", "সোনালী", "রূপালী", "তাজ", "নূর", "আমানত", "বাবা", "ইসলামিয়া", "সিটি", "গ্রীন", "পপুলার"]
SHOP_B = ["স্টোর", "ট্রেডার্স", "জেনারেল স্টোর", "ফার্মেসী", "এন্টারপ্রাইজ", "হার্ডওয়্যার", "লাইব্রেরী", "সুপার শপ",
          "মেডিকেল হল", "ভ্যারাইটিজ স্টোর", "বস্ত্রালয়", "ইলেকট্রনিক্স"]
SHOP_EN_A = ["Rahman", "New Modern", "Al-Amin", "Madina", "Bismillah", "City", "Green", "Popular", "Sonali", "Noor", "Taj", "Haque"]
SHOP_EN_B = ["Store", "Traders", "General Store", "Pharmacy", "Enterprise", "Hardware", "Super Shop", "Electronics"]
AREAS = ["মিরপুর রোড, ঢাকা", "আগ্রাবাদ, চট্টগ্রাম", "জিন্দাবাজার, সিলেট", "সাহেব বাজার, রাজশাহী", "ডাকবাংলো মোড়, খুলনা",
         "কান্দিরপাড়, কুমিল্লা", "স্টেশন রোড, রংপুর", "চৌহাট্টা, সিলেট", "লালখান বাজার, চট্টগ্রাম", "নিউ মার্কেট, ঢাকা",
         "সদর রোড, বরিশাল", "চরপাড়া, ময়মনসিংহ"]
AREAS_EN = ["Mirpur Road, Dhaka", "Agrabad, Chattogram", "Zindabazar, Sylhet", "Shaheb Bazar, Rajshahi", "Station Road, Rangpur"]
ITEMS_BN = [("চাল (মিনিকেট)", "কেজি", 62, 85), ("মসুর ডাল", "কেজি", 105, 140), ("সয়াবিন তেল", "লিটার", 160, 195),
            ("চিনি", "কেজি", 120, 145), ("আটা", "কেজি", 50, 70), ("লবণ", "প্যাকেট", 35, 45), ("পেঁয়াজ", "কেজি", 50, 120),
            ("রসুন", "কেজি", 160, 240), ("আদা", "কেজি", 180, 280), ("আলু", "কেজি", 25, 60), ("ডিম", "ডজন", 120, 160),
            ("তরল দুধ", "লিটার", 85, 100), ("চা পাতা", "প্যাকেট", 90, 140), ("বিস্কুট", "প্যাকেট", 20, 60),
            ("সাবান", "পিস", 40, 90), ("ডিটারজেন্ট পাউডার", "কেজি", 110, 180), ("টুথপেস্ট", "পিস", 80, 160),
            ("মরিচ গুঁড়া", "প্যাকেট", 40, 80), ("হলুদ গুঁড়া", "প্যাকেট", 40, 80), ("সরিষার তেল", "লিটার", 220, 300),
            ("মুড়ি", "কেজি", 80, 110), ("চিড়া", "কেজি", 70, 100), ("সুজি", "প্যাকেট", 30, 60), ("নুডলস", "প্যাকেট", 15, 40),
            ("প্যারাসিটামল ৫০০", "পাতা", 10, 15), ("ওমিপ্রাজল ২০", "পাতা", 50, 80), ("খাবার স্যালাইন", "পিস", 6, 8),
            ("ভিটামিন সি", "পাতা", 30, 50), ("ব্যান্ডেজ", "পিস", 20, 60), ("খাতা (১২০ পাতা)", "পিস", 40, 70),
            ("বল পেন", "পিস", 8, 15), ("পেন্সিল", "পিস", 8, 12), ("এ-৪ কাগজ", "রিম", 420, 560), ("এলইডি বাল্ব", "পিস", 120, 300),
            ("সুইচ বোর্ড", "পিস", 150, 400), ("পেরেক", "কেজি", 140, 180), ("বৈদ্যুতিক তার", "গজ", 25, 60),
            ("লুঙ্গি", "পিস", 350, 900), ("গামছা", "পিস", 120, 250), ("শার্ট", "পিস", 650, 1500)]
ITEMS_EN = [("Rice (Miniket)", "kg", 62, 85), ("Lentil", "kg", 105, 140), ("Soybean Oil", "L", 160, 195), ("Sugar", "kg", 120, 145),
            ("Flour", "kg", 50, 70), ("Salt", "pkt", 35, 45), ("Onion", "kg", 50, 120), ("Eggs", "dozen", 120, 160),
            ("Milk 1L", "pcs", 85, 100), ("Tea 400g", "pkt", 180, 260), ("Biscuit", "pkt", 20, 60), ("Soap", "pcs", 40, 90),
            ("Toothpaste", "pcs", 80, 160), ("Paracetamol 500mg", "strip", 10, 15), ("Omeprazole 20mg", "strip", 50, 80),
            ("Notebook", "pcs", 40, 70), ("Ball Pen", "pcs", 8, 15), ("A4 Paper", "ream", 420, 560), ("LED Bulb 12W", "pcs", 120, 300),
            ("Shirt", "pcs", 650, 1500), ("Detergent 1kg", "pcs", 110, 180), ("Noodles", "pkt", 15, 40)]
LAB = {
    "bn": dict(memo="ক্যাশ মেমো", no=["মেমো নং", "ক্রমিক নং", "ইনভয়েস নং", "রশিদ নং"], date="তারিখ", phone=["মোবাইল", "ফোন", "মোবাইল নং"],
               cols=["ক্রঃ", "বিবরণ", "পরিমাণ", "দর", "টাকা"], sub=["মোট", "উপমোট"], disc=["ছাড়", "ডিসকাউন্ট"],
               vat=["ভ্যাট", "মূসক"], total=["সর্বমোট", "নীট মোট", "সর্বমোট টাকা"], thanks="ধন্যবাদ, আবার আসবেন", tk="টাকা"),
    "en": dict(memo="CASH MEMO", no=["Invoice No", "Memo No", "Bill No", "Receipt No"], date="Date", phone=["Mobile", "Phone", "Cell"],
               cols=["SL", "Description", "Qty", "Rate", "Amount"], sub=["Subtotal", "Sub Total"], disc=["Discount", "Less"],
               vat=["VAT", "Tax"], total=["Grand Total", "Net Total", "Total Payable"], thanks="Thank you! Come again", tk="Tk"),
}


def to_bn(s: str) -> str:
    return str(s).translate(str.maketrans("0123456789", BN_DIGITS))


def _num(x, bn, decimals=None):
    s = f"{x:,.2f}" if decimals == 2 or (decimals is None and abs(x - round(x)) > 1e-9) else f"{round(x):,}"
    return to_bn(s) if bn else s


def _jnum(x):
    return int(round(x)) if abs(x - round(x)) < 1e-9 else round(float(x), 2)


def make_doc(rng: random.Random) -> dict:
    """Content + ground truth (no rendering)."""
    lang = "bn" if rng.random() < 0.7 else "en"
    bn_digits = lang == "bn" and rng.random() < 0.6
    L = LAB[lang]
    if lang == "bn":
        shop = f"{rng.choice(SHOP_A)} {rng.choice(SHOP_B)}"
        addr = f"{to_bn(rng.randint(1, 250))}/{rng.choice('কখগ')}, {rng.choice(AREAS)}"
    else:
        shop = f"{rng.choice(SHOP_EN_A)} {rng.choice(SHOP_EN_B)}"
        addr = f"{rng.randint(1, 250)}/{rng.choice('ABC')}, {rng.choice(AREAS_EN)}"
    y, m, d = rng.randint(2021, 2026), rng.randint(1, 12), rng.randint(1, 28)
    fmt = rng.randrange(5)
    if fmt == 0:
        ds = f"{d:02d}/{m:02d}/{y}"
    elif fmt == 1:
        ds = f"{d:02d}-{m:02d}-{y}"
    elif fmt == 2:
        ds = f"{d:02d}.{m:02d}.{y % 100:02d}"
    elif fmt == 3:
        ds = f"{d} {(BN_MONTHS if lang == 'bn' else EN_MONTHS)[m - 1]} {y}"
    else:
        ds = f"{y}-{m:02d}-{d:02d}"
    if bn_digits:
        ds = to_bn(ds)
    inv = rng.choice([str(rng.randint(100, 99999)), f"INV-{y}-{rng.randint(1, 9999):04d}", f"{rng.randint(1, 999):03d}/{y % 100}"])
    phone = "01" + str(rng.choice([3, 4, 5, 6, 7, 8, 9])) + "".join(str(rng.randrange(10)) for _ in range(8))
    pool = ITEMS_BN if lang == "bn" else ITEMS_EN
    items = []
    for name, unit, lo, hi in rng.sample(pool, rng.randint(1, min(9, len(pool)))):
        frac = unit in ("কেজি", "লিটার", "গজ", "kg", "L")
        qty = rng.choice([1, 1, 1, 2, 2, 3, 4, 5, 6, 10] + ([0.5, 1.5, 2.5] if frac else []))
        rate = rng.randint(lo, hi) if rng.random() < 0.85 else rng.randint(lo, hi) + 0.5
        items.append(dict(name=name, qty=_jnum(qty), unit=unit, unit_price=_jnum(rate), amount=_jnum(qty * rate)))
    sub = sum(i["amount"] for i in items)
    disc = _jnum(round(sub * rng.choice([0.02, 0.05, 0.1]))) if rng.random() < 0.3 else None
    vat = _jnum(round((sub - (disc or 0)) * rng.choice([0.05, 0.075]))) if rng.random() < 0.3 else None
    total = _jnum(sub - (disc or 0) + (vat or 0))
    gt = dict(shop=shop, date=f"{y:04d}-{m:02d}-{d:02d}", invoice_no=inv, phone=phone,
              items=[{k: v for k, v in i.items() if k != "unit"} for i in items],
              subtotal=_jnum(sub) if (disc or vat) else None, discount=disc, vat=vat, total=total)
    return dict(lang=lang, bn_digits=bn_digits, L=L, shop=shop, addr=addr, date_str=ds, inv=inv, phone=phone,
                items=items, sub=sub, disc=disc, vat=vat, total=total, gt=gt, layout=rng.choice(["table", "table", "thermal"]))


def _lines(doc, rng):
    """-> list of rows; each row = list of (x_frac, text, align, scale, bold)."""
    L, bn = doc["L"], doc["bn_digits"]
    N = lambda x: _num(x, bn)
    ph = to_bn(doc["phone"][:5] + "-" + doc["phone"][5:]) if bn else doc["phone"][:5] + "-" + doc["phone"][5:]
    rows = [[(0.5, doc["shop"], "c", 1.6, True)], [(0.5, doc["addr"], "c", 0.9, False)],
            [(0.5, f"{rng.choice(L['phone'])}: {ph}", "c", 0.9, False)], [(0.5, L["memo"], "c", 1.1, True)], "rule",
            [(0.0, f"{rng.choice(L['no'])}: {to_bn(doc['inv']) if bn else doc['inv']}", "l", 1, False),
             (1.0, f"{L['date']}: {doc['date_str']}", "r", 1, False)], "rule"]
    if doc["layout"] == "table":
        c = L["cols"]
        rows.append([(0.0, c[0], "l", 1, True), (0.08, c[1], "l", 1, True), (0.62, c[2], "r", 1, True),
                     (0.80, c[3], "r", 1, True), (1.0, c[4], "r", 1, True)])
        rows.append("rule")
        for k, it in enumerate(doc["items"], 1):
            q = f"{N(it['qty'])} {it['unit']}" if rng.random() < 0.5 else N(it["qty"])
            rows.append([(0.0, N(k), "l", 1, False), (0.08, it["name"], "l", 1, False), (0.62, q, "r", 1, False),
                         (0.80, N(it["unit_price"]), "r", 1, False), (1.0, N(it["amount"]), "r", 1, False)])
    else:
        for it in doc["items"]:
            rows.append([(0.0, it["name"], "l", 1, False)])
            rows.append([(0.06, f"{N(it['qty'])} x {N(it['unit_price'])}", "l", 1, False), (1.0, N(it["amount"]), "r", 1, False)])
    rows.append("rule")
    if doc["disc"] or doc["vat"]:
        rows.append([(0.45, rng.choice(L["sub"]), "l", 1, False), (1.0, N(doc["sub"]), "r", 1, False)])
    if doc["disc"]:
        rows.append([(0.45, rng.choice(L["disc"]), "l", 1, False), (1.0, N(doc["disc"]), "r", 1, False)])
    if doc["vat"]:
        rows.append([(0.45, rng.choice(L["vat"]), "l", 1, False), (1.0, N(doc["vat"]), "r", 1, False)])
    tot = rng.choice(L["total"]) if (doc["disc"] or doc["vat"]) else rng.choice(L["total"] + L["sub"][:1])
    rows.append([(0.45, tot, "l", 1.15, True), (1.0, rng.choice(["", "", "৳ "]) + N(doc["total"]) + (f" {L['tk']}" if rng.random() < 0.4 else ""), "r", 1.15, True)])
    rows += ["gap", [(0.5, L["thanks"], "c", 0.9, False)]]
    return rows


def render(doc, fonts: list, rng: random.Random):
    """-> (PIL image, plain text of the memo in reading order)."""
    W = rng.randint(820, 1100) if doc["layout"] == "table" else rng.randint(560, 700)
    base = rng.randint(24, 32)
    font_path = rng.choice(fonts)
    cache = {}

    def F(scale, bold):
        key = (scale, bold)
        if key not in cache:
            size = int(base * scale)
            f = ImageFont.truetype(font_path, size, layout_engine=ImageFont.Layout.RAQM)
            try:
                if bold:
                    f.set_variation_by_axes([700] + ([100] if len(f.get_variation_axes()) > 1 else []))
            except Exception:
                pass
            cache[key] = f
        return cache[key]

    rows = _lines(doc, rng)
    lh = int(base * 1.7)
    H = 60 + sum(int(lh * (max(s for _, _, _, s, _ in r) if isinstance(r, list) else 0.5)) for r in rows) + 60
    paper = tuple(int(c) for c in np.clip(np.array([250, 248, 240]) + rng.randint(-12, 5), 0, 255))
    img = Image.new("RGB", (W, H), paper)
    dr = ImageDraw.Draw(img)
    ink = (rng.randint(0, 40), rng.randint(0, 40), rng.randint(0, 70))
    margin, y, text = int(W * 0.06), 40, []
    for r in rows:
        if r == "rule":
            dr.line([(margin, y + lh // 4), (W - margin, y + lh // 4)], fill=ink, width=2)
            y += lh // 2
            continue
        if r == "gap":
            y += lh // 2
            continue
        sc = max(s for _, _, _, s, _ in r)
        parts = []
        for xf, t, al, s, b in r:
            f = F(s, b)
            w = dr.textlength(t, font=f)
            x = margin + xf * (W - 2 * margin)
            x = x - w / 2 if al == "c" else (x - w if al == "r" else x)
            dr.text((x, y), t, font=f, fill=ink)
            parts.append(t)
        text.append("  ".join(parts))
        y += int(lh * sc)
    ang = rng.uniform(-1.8, 1.8)
    img = img.rotate(ang, resample=Image.BICUBIC, expand=True, fillcolor=tuple(max(0, c - 40) for c in paper))
    if rng.random() < 0.6:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 1.0)))
    a = np.asarray(img).astype(np.float32)
    a = a * rng.uniform(0.85, 1.05) + rng.uniform(-15, 10) + np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(2, 9), a.shape)
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=rng.randint(45, 90))
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB"), "\n".join(text)


def get_fonts(cfg, out: Path) -> dict:
    """Downloads the Google Fonts (OFL) Bangla fonts once (they include Latin glyphs); -> {'train': [...], 'test': [...]}."""
    from urllib.parse import quote
    d = Path(out) / "fonts"
    d.mkdir(parents=True, exist_ok=True)
    res = {}
    for kind, names in (("train", cfg.train_fonts), ("test", cfg.test_fonts)):
        res[kind] = []
        for n in names:
            p = d / n.split("/")[-1].replace("[", "_").replace("]", "").replace(",", "_")
            if not p.exists():
                import requests
                r = requests.get(cfg.fonts_url + quote(n), timeout=120)
                r.raise_for_status()
                p.write_bytes(r.content)
            res[kind].append(str(p))
    return res


def generate(n: int, seed: int, fonts: list, out_dir: Path, prefix: str) -> list[dict]:
    """Deterministic; a finished set is reused from out_dir (records json + images) instead of being re-rendered."""
    import json
    import logging
    import time
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = out_dir / f"{prefix}_records.json"
    sig = [n, seed, [Path(f).name for f in fonts]]
    if meta.exists():
        m = json.loads(meta.read_text(encoding="utf-8"))
        if m.get("sig") == sig and all(Path(r["image"]).exists() for r in m["recs"]):
            return m["recs"]
    log, t0 = logging.getLogger(__name__), time.time()
    recs = []
    for i in range(n):
        rng = random.Random(seed * 100_003 + i)
        doc = make_doc(rng)
        img, text = render(doc, fonts, rng)
        p = out_dir / f"{prefix}_{i:05d}.jpg"
        img.save(p, quality=92)
        recs.append(dict(id=p.stem, image=str(p), text=text, gt=doc["gt"], lang=doc["lang"], bn_digits=doc["bn_digits"],
                         layout=doc["layout"]))
        if (i + 1) % 250 == 0 or i + 1 == n:
            log.info("rendered %s: %d / %d (%.0f s)", prefix, i + 1, n, time.time() - t0)
    meta.write_text(json.dumps({"sig": sig, "recs": recs}, ensure_ascii=False), encoding="utf-8")
    return recs
