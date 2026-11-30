# Memo / receipt OCR → JSON — results

Photo of a Bangladeshi cash memo → Tesseract (`ben+eng`, LSTM) → JSON with shop, date, invoice no, phone, line items
(name, qty, unit price, amount), subtotal, discount, VAT and total. 2,000 synthetic training memos;
400 synthetic test memos rendered with fonts never used in training. Runtime 9.7 min (cuda).

![samples](figures/samples.jpg)

## OCR quality (synthetic test, character error rate vs the rendered text)
| lang   | bangla_digits   | layout   |   count |   mean |
|:-------|:----------------|:---------|--------:|-------:|
| bn     | False           | table    |      68 |  0.170 |
| bn     | False           | thermal  |      32 |  0.129 |
| bn     | True            | table    |     114 |  0.170 |
| bn     | True            | thermal  |      66 |  0.153 |
| en     | False           | table    |      81 |  0.117 |
| en     | False           | thermal  |      39 |  0.093 |
| all    |                 |          |     400 |  0.146 |

## Extraction results
Field accuracy = share of memos where the field is exactly right (shop: ≥ 85 % string similarity; numbers ± 0.01).
Item F1 = line items with matching name (≥ 60 % similar), qty and amount. Doc exact = every field and every item right.
CORD v2 is scored on its own annotations only (items, subtotal, tax, discount, total; amounts as whole numbers).

| model                                 | test                     |   n |   valid_json |    shop |    date |   invoice_no |   phone |   total |   item_precision |   item_recall |   item_f1 |   doc_exact |
|:--------------------------------------|:-------------------------|----:|-------------:|--------:|--------:|-------------:|--------:|--------:|-----------------:|--------------:|----------:|------------:|
| Rules (regex)                         | synthetic (unseen fonts) | 400 |        1.000 |   0.860 |   0.945 |        0.718 |   0.965 |   0.770 |            0.775 |         0.634 |     0.697 |       0.185 |
| Rules (regex)                         | CORD v2                  | 100 |        1.000 | nan     | nan     |      nan     | nan     |   0.280 |            0.279 |         0.048 |     0.082 |       0.020 |
| Qwen2.5-1.5B-Instruct zero-shot       | synthetic (unseen fonts) | 400 |        0.995 |   0.573 |   0.792 |        0.645 |   0.802 |   0.432 |            0.403 |         0.326 |     0.361 |       0.015 |
| Qwen2.5-1.5B-Instruct zero-shot       | CORD v2                  | 100 |        0.930 | nan     | nan     |      nan     | nan     |   0.170 |            0.124 |         0.100 |     0.110 |       0.030 |
| Qwen2.5-1.5B-Instruct + LoRA          | synthetic (unseen fonts) | 400 |        1.000 |   0.963 |   0.945 |        0.838 |   0.935 |   0.840 |            0.889 |         0.887 |     0.888 |       0.463 |
| Qwen2.5-1.5B-Instruct + LoRA          | CORD v2                  | 100 |        1.000 | nan     | nan     |      nan     | nan     |   0.000 |            0.016 |         0.016 |     0.016 |       0.000 |
| Qwen2.5-7B-Instruct zero-shot (4-bit) | synthetic (unseen fonts) | 400 |        1.000 |   0.917 |   0.963 |        0.792 |   0.965 |   0.723 |            0.644 |         0.635 |     0.640 |       0.072 |
| Qwen2.5-7B-Instruct zero-shot (4-bit) | CORD v2                  | 100 |        1.000 | nan     | nan     |      nan     | nan     |   0.250 |            0.246 |         0.199 |     0.220 |       0.050 |

![fields](figures/field_accuracy.png)
![lora](figures/lora_loss.png)

## Examples (Qwen2.5-1.5B-Instruct + LoRA, synthetic test)
**test_00000**

```
I - rd
সততা ট্রেডার্স
২৪৭/ক, স্টেশন রোড, রংপুর
ফোন: 01959-224196
ক্যাশ মেমো
রশিদ নং: INV-2021-3517 তারিখ: 02.05.21
ভ্রুঃ বিবরণ পরিমাণ দর টাকা
1 . খাবার স্যালাইন 1 8 8
2 wwe 2 লিটার 86 172
3. বিস্কুট 1 প্যাকেট 43 43
4 মরিচ গুঁড়া 6 প্যাকেট 69.50 417
5 . পেঁয়াজ 0.50 কেজি 119 59.50 |
6 লুঙ্গি 4 fm 355 1,420
মোট $2,119.50 টাক!
ধন্যবাদ, আবার আসবেন
```
predicted: `{"shop": "সততা ট্রেডার্স", "date": "2021-05-02", "invoice_no": "INV-2021-3517", "phone": "01959224196", "items": [{"name": "খাবার স্যালাইন", "qty": 1.0, "unit_price": 8.0, "amount": 8.0}, {"name": "হলুদ গুঁড়া", "qty": 2.0, "unit_price": 86.0, "amount": 172.0}, {"name": "বিস্কুট", "qty": 1.0, "unit_price": 43.0, "amount": 43.0}, {"name": "মরিচ গুঁড়া", "qty": 6.0, "unit_price": 69.5, "amount": 417.0}, {"name": "পেঁয়াজ", "qty": 0.5, "unit_price": 119.0, "amount": 59.5}, {"name": "লুঙ্গি", "qty": 4.0, "unit_price": 355.0, "amount": 1420.0}], "subtotal": null, "discount": null, "vat": null, "tot`

gold: `{"shop": "সততা ট্রেডার্স", "date": "2021-05-02", "invoice_no": "INV-2021-3517", "phone": "01959224196", "items": [{"name": "খাবার স্যালাইন", "qty": 1.0, "unit_price": 8.0, "amount": 8.0}, {"name": "তরল দুধ", "qty": 2.0, "unit_price": 86.0, "amount": 172.0}, {"name": "বিস্কুট", "qty": 1.0, "unit_price": 43.0, "amount": 43.0}, {"name": "মরিচ গুঁড়া", "qty": 6.0, "unit_price": 69.5, "amount": 417.0}, {"name": "পেঁয়াজ", "qty": 0.5, "unit_price": 119.0, "amount": 59.5}, {"name": "লুঙ্গি", "qty": 4.0, "unit_price": 355.0, "amount": 1420.0}], "subtotal": null, "discount": null, "vat": null, "total":`

**test_00001**

```
বাবা এন্টারপ্রাইজ
৯০/ক, কান্দিরপাড়, কুমিল্লা
ফোনঃ ০১৩৮১-৫২০৯৬৮
ক্যাশ মেমোে
ক্রমিক নং: ঢাবঘ-২০২৫-৪৮৫৬ তারিখ: ১৫/০১/২০২৫
ক্রঃ বিবরণ পরিমাণ দর টাকা!
১ ওমিপ্রাজল ২০ ১ পাতা ৫২ ৫২
২ খাবার স্যালাইন ১ © ৬
৩ আদা ৫ ২৬৬ ১,৩৩০
উপমোট ১৩৮৮
মুসক ৬৯
সর্বমোট ১,৪৫৭
ধন্যবাদ, আবার আসবেন
```
predicted: `{"shop": "বাবা এন্টারপ্রাইজ", "date": "2025-01-15", "invoice_no": "INV-2025-4856", "phone": "01381520968", "items": [{"name": "ওমিপ্রাজল 20", "qty": 1.0, "unit_price": 52.0, "amount": 52.0}, {"name": "খাবার স্যালাইন", "qty": 1.0, "unit_price": 6.0, "amount": 6.0}, {"name": "আদা", "qty": 5.0, "unit_price": 266.0, "amount": 1330.0}], "subtotal": 1388.0, "discount": null, "vat": 69.0, "total": 1457.0}`

gold: `{"shop": "বাবা এন্টারপ্রাইজ", "date": "2025-01-15", "invoice_no": "INV-2025-4856", "phone": "01381520968", "items": [{"name": "ওমিপ্রাজল 20", "qty": 1.0, "unit_price": 52.0, "amount": 52.0}, {"name": "খাবার স্যালাইন", "qty": 1.0, "unit_price": 6.0, "amount": 6.0}, {"name": "আদা", "qty": 5.0, "unit_price": 266.0, "amount": 1330.0}], "subtotal": 1388.0, "discount": null, "vat": 69.0, "total": 1457.0}`

**test_00002**

```
আদর্শ ভ্যারাইটিজ স্টোর
২৪১, নিউ মার্কেট, ঢাকা
মোবাইল নং: 01996-587686
ক্যাশ মেমো
রোলার
ইনভয়েস নং: 59483 তারিখ: 26.08.23
a
ক্রঃ বিবরণ পরিমাণ দর টাকা
রাাোঢোঢযরটোোাাারাাটাঢযঢটাটারর
1 মনসুর ডাল 4 কেজি 128 512
2 পেক্সিল 5 ৪ 40
3 সয়াবিনতেল 10 লিটার 171.50 1,715
4 প্যারাসিটামল ৫০০ 5 পাতা 13 65
5 মটা 2 কেজি 62 124
6 ভিটামিনসি 10 48 480
7 ডিম 10 ডজন 156 1,560
8 চাপাতা 1 131 131
9 লবণ 1প্যাকেট 36 36
মোট 4
```
predicted: `{"shop": "আদর্শ ভ্যারাইটিজ স্টোর", "date": "2023-08-26", "invoice_no": "59483", "phone": "01996587686", "items": [{"name": "মসুর ডাল", "qty": 4.0, "unit_price": 128.0, "amount": 512.0}, {"name": "পেন্সিল", "qty": 5.0, "unit_price": 8.0, "amount": 40.0}, {"name": "সয়াবিন তেল", "qty": 10.0, "unit_price": 171.5, "amount": 1715.0}, {"name": "প্যারাসিটামল 500", "qty": 5.0, "unit_price": 13.0, "amount": 65.0}, {"name": "মুড়ি", "qty": 2.0, "unit_price": 62.0, "amount": 124.0}, {"name": "ভিটামিন সি", "qty": 10.0, "unit_price": 48.0, "amount": 480.0}, {"name": "ডিম", "qty": 10.0, "unit_price": 156.0,`

gold: `{"shop": "আদর্শ ভ্যারাইটিজ স্টোর", "date": "2023-08-26", "invoice_no": "59483", "phone": "01996587686", "items": [{"name": "মসুর ডাল", "qty": 4.0, "unit_price": 128.0, "amount": 512.0}, {"name": "পেন্সিল", "qty": 5.0, "unit_price": 8.0, "amount": 40.0}, {"name": "সয়াবিন তেল", "qty": 10.0, "unit_price": 171.5, "amount": 1715.0}, {"name": "প্যারাসিটামল 500", "qty": 5.0, "unit_price": 13.0, "amount": 65.0}, {"name": "আটা", "qty": 2.0, "unit_price": 62.0, "amount": 124.0}, {"name": "ভিটামিন সি", "qty": 10.0, "unit_price": 48.0, "amount": 480.0}, {"name": "ডিম", "qty": 10.0, "unit_price": 156.0, "`

## Notes
- The synthetic memos imitate common Bangladeshi layouts, but real handwriting, stamps and crumpled thermal paper are
  harder. Attach your own labelled photos to measure that (they are scored but never published).
- CORD receipts are Indonesian (English text, Rupiah), so they test transfer to a real camera / layout, not Bangla.
