"""Figures + results/REPORT.md (aggregate scores, synthetic examples only - own photos are never published)."""
from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})


def samples(paths, path, h=900):
    ims = [Image.open(p).convert("RGB") for p in paths]
    ims = [im.resize((int(im.width * h / im.height), h)) for im in ims]
    c = Image.new("RGB", (sum(i.width for i in ims) + 20 * (len(ims) - 1), h), "white")
    x = 0
    for im in ims:
        c.paste(im, (x, 0)); x += im.width + 20
    c.save(path, quality=88)


def field_plot(res: pd.DataFrame, path):
    cols = [c for c in ["shop", "date", "invoice_no", "phone", "total", "item_f1", "doc_exact"] if c in res]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    w = 0.8 / max(len(res), 1)
    x = np.arange(len(cols))
    for i, (_, r) in enumerate(res.iterrows()):
        ax.bar(x + i * w - 0.4 + w / 2, [100 * float(r[c]) for c in cols], w, label=r["model"])
    ax.set_xticks(x, cols); ax.set_ylabel("%"); ax.set_ylim(0, 105)
    ax.set_title("Synthetic test memos (fonts unseen in training): field accuracy, item F1, whole-document exact", loc="left")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def history_plot(h: pd.DataFrame, path):
    if "step" not in h:
        return
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(h["step"], h["train_loss"], marker=".", label="train"); ax.plot(h["step"], h["val_loss"], marker=".", label="val")
    ax.set_xlabel("optimizer step"); ax.set_ylabel("loss (JSON tokens)"); ax.legend(frameon=False)
    ax.set_title("LoRA fine-tuning", loc="left")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def build(out: Path, s: dict, ocr_tab, res, examples):
    rep = Path(out) / "report"
    (rep / "figures").mkdir(parents=True, exist_ok=True)
    for f in list(Path(out, "figures").glob("*.png")) + list(Path(out, "figures").glob("*.jpg")):
        shutil.copy(f, rep / "figures" / f.name)
    show = [c for c in ["model", "test", "n", "valid_json", "shop", "date", "invoice_no", "phone", "total", "item_precision",
                        "item_recall", "item_f1", "doc_exact"] if c in res]
    ex = "\n\n".join(f"**{r.id}**\n\n```\n{r.ocr}\n```\npredicted: `{r.predicted}`\n\ngold: `{r.gold}`" for r in examples.itertuples())
    md = f"""# Memo / receipt OCR → JSON — results

Photo of a Bangladeshi cash memo → Tesseract (`ben+eng`, LSTM) → JSON with shop, date, invoice no, phone, line items
(name, qty, unit price, amount), subtotal, discount, VAT and total. {s['n_train']:,} synthetic training memos;
{s['n_test']:,} synthetic test memos rendered with fonts never used in training. Runtime {s['runtime_min']} min ({s['device']}).

![samples](figures/samples.jpg)

## OCR quality (synthetic test, character error rate vs the rendered text)
{ocr_tab.to_markdown(index=False, floatfmt='.3f')}

## Extraction results
Field accuracy = share of memos where the field is exactly right (shop: ≥ 85 % string similarity; numbers ± 0.01).
Item F1 = line items with matching name (≥ 60 % similar), qty and amount. Doc exact = every field and every item right.
CORD v2 is scored on its own annotations only (items, subtotal, tax, discount, total; amounts as whole numbers).

{res[show].to_markdown(index=False, floatfmt='.3f')}

![fields](figures/field_accuracy.png)
![lora](figures/lora_loss.png)

## Examples ({s['best_model']}, synthetic test)
{ex}

## Notes
- The synthetic memos imitate common Bangladeshi layouts, but real handwriting, stamps and crumpled thermal paper are
  harder. Attach your own labelled photos to measure that (they are scored but never published).
- CORD receipts are Indonesian (English text, Rupiah), so they test transfer to a real camera / layout, not Bangla.
"""
    (rep / "REPORT.md").write_text(md, encoding="utf-8")
