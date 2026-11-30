---
library_name: peft
base_model: Qwen/Qwen2.5-1.5B-Instruct
language: [bn, en]
tags: [document-ai, ocr, receipt, invoice, key-information-extraction, bangla, lora, json]
license: apache-2.0
---
# Qwen2.5-1.5B + LoRA: Bangla / English memo OCR text → JSON

LoRA adapter that turns noisy Tesseract (`ben+eng`) OCR text of Bangladeshi cash memos and receipts into JSON:
`shop, date (YYYY-MM-DD), invoice_no, phone, items[name, qty, unit_price, amount], subtotal, discount, vat, total`.

- Trained on synthetic memos rendered with real Bangla fonts and passed through the *real* OCR, so it learns to fix
  typical OCR errors: lost decimal points, Bangla/Latin digit confusion, and broken words. It uses qty × rate =
  amount and the sum of the items as checks.
- `adapter/`: PEFT folder (`PeftModel.from_pretrained(base, repo, subfolder="adapter")`). `bangla_memo_json_lora.pth`
  holds the same weights as a plain state dict, plus the LoRA config.
- Use the exact prompt from `src/prompts.py` (GitHub repo). Results against rules / zero-shot 1.5B / 7B on synthetic
  memos with unseen fonts and on CORD v2 real receipts are in `results/REPORT.md`.
- Limits: printed memos only (no handwriting); synthetic training layouts are simpler than many real memos.
