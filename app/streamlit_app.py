"""Streamlit: photo of a cash memo -> OCR (Tesseract ben+eng) -> JSON (rules, or the LoRA-tuned LLM).

    MODEL_ID=your-hf-user/qwen2.5-1.5b-bangla-memo-json-lora streamlit run app/streamlit_app.py
"""
import json
import os
import sys
from pathlib import Path

for p in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]):
    sys.path.insert(0, str(p))

import streamlit as st
from PIL import Image

from src.config import Config
from src.ocr import ocr_image, setup_tessdata
from src.parse import extract_json, normalize, rules
from src.prompts import messages

MODEL_ID = os.environ.get("MODEL_ID", "")
BASE = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
st.set_page_config(page_title="মেমো → JSON", page_icon="🧾", layout="wide")


@st.cache_resource
def tess():
    return setup_tessdata(Config(), Path("/tmp/memo"))


@st.cache_resource
def llm():
    from huggingface_hub import snapshot_download

    from src.llm import HFChat
    ad = snapshot_download(MODEL_ID, allow_patterns=["adapter/*"])
    return HFChat(BASE, adapter=str(Path(ad) / "adapter"), batch=1)


st.title("🧾 ক্যাশ মেমো / রসিদ → JSON")
st.caption("ছবি থেকে Tesseract (বাংলা + ইংরেজি) দিয়ে লেখা পড়ে দোকান, তারিখ, আইটেম, মোট টাকা আলাদা করে।")
up = st.file_uploader("মেমোর ছবি", type=["jpg", "jpeg", "png", "webp"])
use_llm = st.toggle("LoRA-টিউন করা LLM ব্যবহার করুন (ধীর, বেশি নির্ভুল)", value=bool(MODEL_ID), disabled=not MODEL_ID)
if up is None:
    st.stop()
img = Image.open(up).convert("RGB")
c1, c2 = st.columns([1, 1])
c1.image(img, use_container_width=True)
with st.spinner("OCR চলছে…"):
    text = ocr_image(img, "ben+eng", 4, tess())
with c2.expander("OCR টেক্সট", expanded=False):
    st.text(text)
if use_llm:
    with st.spinner("LLM JSON বানাচ্ছে…"):
        out = llm().generate([messages(text)], max_new_tokens=640)[0]
        j = extract_json(out)
        result = normalize(j) if j is not None else rules(text)
else:
    result = rules(text)
c2.json(result)
c2.download_button("JSON ডাউনলোড", json.dumps(result, ensure_ascii=False, indent=1), "memo.json", "application/json")
