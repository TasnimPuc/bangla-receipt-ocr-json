# Bangla Memo / Receipt OCR → JSON 🧾

![repo health](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/TasnimPuc/bangla-receipt-ocr-json/main/.github/health/badge.json)

Photo of a Bangladeshi cash memo or shop receipt (Bangla and/or English) → Tesseract `ben+eng` OCR → clean JSON:

```json
{"shop": "আল-আমিন এন্টারপ্রাইজ", "date": "2025-01-07", "invoice_no": "64836", "phone": "01609668787",
 "items": [{"name": "চাল (মিনিকেট)", "qty": 1, "unit_price": 84, "amount": 84}, ...],
 "subtotal": 1821, "discount": null, "vat": 137, "total": 1958}
```

- **No Bangla receipt dataset? Make one.**
  - Synthetic memos use real Bangla fonts (Google Fonts, rendered with proper shaping via raqm).
  - There are two layouts: an A5 table memo and a thermal receipt.
  - Labels and digits are either Bangla or English, and dates come in different formats.
  - Every image gets paper tint, rotation, blur, noise and JPEG artefacts.
  - The ground-truth JSON is exact.
  - **Test memos use fonts the model never saw.**
- **Real OCR in the loop.** Every memo goes through Tesseract (tessdata_fast by default). The parsers learn from, and are judged
  on, real OCR mistakes: lost decimal points, ৪ / 4 confusion, broken words.
- **Four parsers compared.**
  - Regex rules that repair amounts using qty × rate = amount.
  - Qwen2.5-1.5B zero-shot.
  - **Qwen2.5-1.5B + LoRA** fine-tuned on OCR text → JSON.
  - Qwen2.5-7B (4-bit) zero-shot.
- **Real receipts too.** CORD v2 test receipts are a real-photo, out-of-domain check. You can also add your own memo
  photos with labels; they are scored but never published.
- **Resume anywhere.** OCR results (per 200 images), LoRA checkpoints and every model's outputs go to your GCS bucket,
  which is created on first use.

## Run on Kaggle (~1.5–2 h on one T4, resumable)
1. Import `notebooks/kaggle_run.ipynb`. Set GPU T4 and Internet On. The notebook installs `tesseract-ocr` and
   downloads the Bangla + English tessdata.
2. Optional:
   - **Your own photos:** add a dataset `my-memos` with your photos, plus `<photo>.json` labels to score them.
   - **Checkpoints:** add the GCS add-on (Cloud Storage) and keep `project_id`.
   - **Publishing:** add the `HF_TOKEN` secret and set `HF_USER`.
3. Run All. Then download `results_for_github.zip` and unzip it here as `results/`.

## Streamlit demo (needs `tesseract-ocr`)
```bash
pip install -r requirements.txt
MODEL_ID=HF_USER/qwen2.5-1.5b-bangla-memo-json-lora streamlit run app/streamlit_app.py   # without MODEL_ID: rules only
```

## Model files
- `bangla_memo_json_lora.pth`: LoRA weights + config.
- `adapter/`: PEFT folder.
- Base model: `Qwen/Qwen2.5-1.5B-Instruct`.
- Prompt: `src/prompts.py`.

## Results
See **[results/REPORT.md](results/REPORT.md)**. It covers OCR CER by language / digits / layout; field accuracy, item
precision / recall / F1 and whole-document exact match for every parser on the synthetic test, CORD v2 and your
photos; the LoRA loss curve; and examples.

## Local / CI
```bash
python -m pytest -q             # generator, Bangla normalisation, rules, scoring, Tesseract, LoRA resume, pipeline + notebook
python tools/build_notebook.py  # regenerate the Kaggle notebook after editing the code
```
CI: `move_to_.github/workflows/` → move to `.github/workflows/`.

## Data & licences
- Fonts: Noto Sans / Serif Bengali, Hind Siliguri, Baloo Da 2, Anek Bangla, Tiro Bangla (SIL Open Font License).
- OCR: Tesseract 5 with `tessdata_fast` (default) or `tessdata_best` `ben` + `eng` (Apache 2.0).
- CORD v2: `naver-clova-ix/cord-v2`, CC BY 4.0 (Park et al., *CORD: A Consolidated Receipt Dataset for Post-OCR
  Parsing*, 2019).
- Models: Qwen2.5 Instruct (Apache 2.0).

**Limitations**
- Printed memos only; handwritten memos need a handwriting OCR model.
- Synthetic layouts are cleaner than many real memos (stamps, carbon copies, crumpled thermal paper).
- CORD measures transfer to real photos, not Bangla.
