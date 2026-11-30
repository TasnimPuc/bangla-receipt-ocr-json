"""Builds notebooks/kaggle_run.ipynb from the repo (self-contained). Run: python tools/build_notebook.py"""
from pathlib import Path

import sys

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nbsteps import cells as step_cells  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

INTRO = """# Bangla Memo / Receipt OCR → JSON — Tesseract ben+eng + LLM parsing (Kaggle)

**Before Run All:** GPU **T4** · Internet **On** (fonts, tessdata, models and CORD from GitHub / Hugging Face).
Optional: *Add Input* a dataset named `my-memos` with your own memo photos (+ `<photo>.json` labels in the same schema
to score them; never published). Add-ons → Google Cloud Services → tick **Cloud Storage** (OCR cache, LoRA
checkpoints and model outputs → resume), and the secret `HF_TOKEN` to publish the adapter and a demo Space.

Pipeline (~1.5–2 h on a T4, resumable): synthetic Bangla / English memos → Tesseract OCR (cached in chunks) → rule
parser → LoRA fine-tune of Qwen2.5-1.5B on OCR text → JSON (checkpointed) → zero-shot 1.5B, 1.5B + LoRA and 7B (4-bit)
on synthetic test (unseen fonts), CORD v2 and your photos → `.pth` + report."""

INSTALL = """!apt-get -qq update > /dev/null && apt-get -qq install -y tesseract-ocr > /dev/null && tesseract --version | head -1
!pip install -q pytesseract rapidfuzz -U peft accelerate bitsandbytes "huggingface_hub>=1.3,<2.0" 2>&1 | tail -1
import importlib.metadata as md, torch, PIL.features
print({p: md.version(p) for p in ("torch", "transformers", "peft", "pytesseract")}, "| raqm:", PIL.features.check("raqm"),
      "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")"""

CONFIG = """import sys
sys.path.insert(0, "/kaggle/working/repo")
from src.config import Config

HF_USER = "YOUR_HF_USERNAME"          # <-- set to publish adapter + demo (needs HF_TOKEN secret)
publish = HF_USER != "YOUR_HF_USERNAME"
cfg = Config(
    work_dir="/kaggle/working/memo",
    project_id="mimic-cxr-training",   # GCS bucket for OCR cache + checkpoints + outputs ("" to skip); created if missing
    n_train=2000, n_test=400,
    evaluate_models=("rules", "small", "small+lora", "big"),
    hub_model_repo=f"{HF_USER}/qwen2.5-1.5b-bangla-memo-json-lora" if publish else "",
    hub_space_repo=f"{HF_USER}/bangla-memo-ocr" if publish else "",
)
if cfg.project_id:
    from src.gcp import check_access
    check_access(cfg.project_id, ("gcs",))"""

SHOW = """import re, shutil, glob
from IPython.display import Markdown, Image, display
rep = f"{cfg.work_dir}/report"
md = open(f"{rep}/REPORT.md", encoding="utf-8").read()
display(Markdown(re.sub(r"!\\[.*?\\]\\(figures/.*?\\)", "", md)))
for f in sorted(glob.glob(f"{rep}/figures/*.png")) + sorted(glob.glob(f"{rep}/figures/*.jpg")):
    display(Image(filename=f))
shutil.make_archive("/kaggle/working/results_for_github", "zip", rep)
print("Results zip  : /kaggle/working/results_for_github.zip -> unzip into the repo as results/")
print("Model files  :", sorted(glob.glob(f"{cfg.work_dir}/model/*")))"""


def main():
    nb = nbf.v4.new_notebook()
    cells = [nbf.v4.new_markdown_cell(INTRO), nbf.v4.new_markdown_cell("## 1 · Setup"), nbf.v4.new_code_cell(INSTALL),
             nbf.v4.new_markdown_cell("## 2 · Project code\nThese cells write the package to `/kaggle/working/repo`. "
                                      "No need to edit them; the steps further down call this code."),
             nbf.v4.new_code_cell("!mkdir -p /kaggle/working/repo/src /kaggle/working/repo/app /kaggle/working/repo/space")]
    files = sorted((ROOT / "src").glob("*.py")) + sorted((ROOT / "app").glob("*.py")) + sorted((ROOT / "space").glob("*"))
    for f in files:
        rel = f.relative_to(ROOT).as_posix()
        cells.append(nbf.v4.new_code_cell(f"%%writefile /kaggle/working/repo/{rel}\n" + f.read_text(encoding="utf-8")))
    cells += [nbf.v4.new_markdown_cell("## 3 · Config\nChange only this cell."), nbf.v4.new_code_cell(CONFIG)]
    steps, n = step_cells(ROOT / "src" / "pipeline.py", 4)
    cells += steps + [nbf.v4.new_markdown_cell(f"## {n} · Results report\nAggregate results only (safe for GitHub)."),
                      nbf.v4.new_code_cell(SHOW)]
    nb["cells"] = cells
    nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                      "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}}
    nbf.write(nb, ROOT / "notebooks" / "kaggle_run.ipynb")
    print("wrote notebooks/kaggle_run.ipynb")


if __name__ == "__main__":
    main()
