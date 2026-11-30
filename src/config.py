from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Config:
    seed: int = 42

    # --- synthetic Bangla / English cash memos (rendered with real Bangla fonts, ground-truth JSON known) ---
    n_train: int = 2000
    n_val: int = 150
    n_test: int = 400
    fonts_url: str = "https://raw.githubusercontent.com/google/fonts/main/ofl/"
    train_fonts: tuple = ("notosansbengali/NotoSansBengali[wdth,wght].ttf", "hindsiliguri/HindSiliguri-Regular.ttf",
                          "balooda2/BalooDa2[wght].ttf", "anekbangla/AnekBangla[wdth,wght].ttf")
    test_fonts: tuple = ("tirobangla/TiroBangla-Regular.ttf", "notoserifbengali/NotoSerifBengali[wdth,wght].ttf")

    # --- OCR: Tesseract 5 LSTM, Bangla + English ---
    tessdata_url: str = "https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/main/"
    tess_model: str = "fast"               # "fast" (~3x quicker, about the same CER on these memos) or "best"
    ocr_lang: str = "ben+eng"
    ocr_psm: int = 4                       # single column of variable-size text (memo lines)
    ocr_workers: int = 0                   # 0 = all CPUs
    ocr_chunk: int = 200                   # OCR results cached to the bucket every 200 images (resume)

    # --- real receipts for an out-of-domain test: CORD v2 (English / Indonesian, CC BY 4.0) + your own photos ---
    use_cord: bool = True
    cord_repo: str = "naver-clova-ix/cord-v2"
    cord_max: int = 100
    own_dirs: list = field(default_factory=lambda: ["/kaggle/input/my-memos"])  # images (+ same-name .json labels)

    # --- parsers ---
    small_model: str = "Qwen/Qwen2.5-1.5B-Instruct"     # zero-shot and LoRA fine-tuned
    big_model: str = "Qwen/Qwen2.5-7B-Instruct"         # zero-shot, 4-bit
    big_4bit: bool = True
    evaluate_models: tuple = ("rules", "small", "small+lora", "big")
    gen_batch: int = 8
    max_new_tokens: int = 640

    # --- LoRA fine-tuning (resumable) ---
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    epochs: int = 2
    batch_size: int = 4
    grad_accum: int = 2
    lr: float = 2e-4
    max_len: int = 1536
    ckpt_every: int = 50
    stop_after_steps: int = 0

    # --- outputs ---
    work_dir: str = "/kaggle/working/memo"
    hub_model_repo: str = ""                # e.g. "your-hf-user/qwen2.5-1.5b-bangla-memo-json-lora" (needs HF_TOKEN)
    hub_space_repo: str = ""                # e.g. "your-hf-user/bangla-memo-ocr"                     (Docker Space)
    hf_token_secret: str = "HF_TOKEN"

    # --- checkpoints / caches in your GCS bucket -> resume after a crash ---
    project_id: str = ""
    bucket: str = ""
    bucket_location: str = "US"
    gcs_prefix: str = "memo-ocr"
    run_name: str = "main"
    local_store: str = ""

    def to_dict(self):
        return asdict(self)
