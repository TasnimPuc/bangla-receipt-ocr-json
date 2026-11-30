"""Tesseract 5 (LSTM, `ben+eng` from tessdata_fast or _best) with light preprocessing, run in parallel and cached to the bucket
in chunks so an interrupted session resumes where OCR stopped.
Parallelism uses threads (each thread drives its own `tesseract` subprocess): no fork() of the notebook kernel, which
can deadlock when the kernel already runs other threads (GCS client, tokenizers). OMP_THREAD_LIMIT=1 stops every
tesseract process from also spawning one OpenMP thread per core (oversubscription)."""
from __future__ import annotations

import json
import logging
import os
import unicodedata
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

log = logging.getLogger(__name__)


def setup_tessdata(cfg, out: Path) -> str:
    """Downloads ben/eng tessdata (fast or best) into work_dir; returns TESSDATA_PREFIX."""
    d = Path(out) / ("tessdata" if cfg.tess_model == "best" else f"tessdata_{cfg.tess_model}")
    d.mkdir(parents=True, exist_ok=True)
    for lang in cfg.ocr_lang.split("+") + ["osd"]:
        f = d / f"{lang}.traineddata"
        if not f.exists():
            import requests
            url = cfg.tessdata_url.replace("tessdata_best", "tessdata_fast") if (lang == "osd" or cfg.tess_model == "fast") else cfg.tessdata_url
            r = requests.get(url + f.name, timeout=600)
            if r.status_code == 200:
                f.write_bytes(r.content)
            elif lang != "osd":
                r.raise_for_status()
    os.environ["TESSDATA_PREFIX"] = str(d)
    return str(d)


def preprocess(img: Image.Image) -> Image.Image:
    g = ImageOps.grayscale(img)
    if g.width < 1000:                                     # Tesseract likes ~30 px x-height
        s = 1000 / g.width
        g = g.resize((int(g.width * s), int(g.height * s)), Image.LANCZOS)
    a = np.asarray(g)
    try:
        import cv2
        a = cv2.adaptiveThreshold(a, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 41, 15)
    except ImportError:
        a = np.where(a > a.mean() - 25, 255, 0).astype(np.uint8)
    return Image.fromarray(a)


def clean(text: str) -> str:
    lines = [" ".join(l.split()) for l in unicodedata.normalize("NFC", text).splitlines()]
    return "\n".join(l for l in lines if l)


def ocr_image(path_or_img, lang="ben+eng", psm=4, tessdata=None, timeout=120) -> str:
    import pytesseract
    if tessdata:
        os.environ["TESSDATA_PREFIX"] = tessdata
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    img = Image.open(path_or_img).convert("RGB") if not isinstance(path_or_img, Image.Image) else path_or_img
    return clean(pytesseract.image_to_string(preprocess(img), lang=lang, config=f"--oem 1 --psm {psm}", timeout=timeout))


def _job(a):
    os.environ["OMP_THREAD_LIMIT"] = "1"                   # one thread per process: no OpenMP oversubscription
    path, lang, psm, td = a
    try:
        return ocr_image(path, lang, psm, td)
    except Exception as e:                                 # one bad image must not stop the run
        return f"<<OCR ERROR: {e}>>"


def run_ocr(recs: list[dict], cfg, out: Path, store, name: str, tessdata: str, lang=None) -> list[str]:
    """OCR for every record (record['image']), cached per chunk locally and in the bucket."""
    lang = lang or cfg.ocr_lang
    res = [None] * len(recs)
    cdir = Path(out) / "ocr"
    cdir.mkdir(parents=True, exist_ok=True)
    workers = cfg.ocr_workers or os.cpu_count() or 2
    os.environ["OMP_THREAD_LIMIT"] = "1"
    t0, done_now = time.time(), 0
    log.info("OCR %s: %d images, %d threads", name, len(recs), workers)
    for c0 in range(0, len(recs), cfg.ocr_chunk):
        part = recs[c0:c0 + cfg.ocr_chunk]
        tag = "" if cfg.tess_model == "best" else f"_{cfg.tess_model}"
        f = cdir / f"{name}_{lang.replace('+', '-')}{tag}_psm{cfg.ocr_psm}_{c0:05d}_{len(part)}.json"
        key = f"ocr/{f.name}"
        if not f.exists() and store is not None:
            store.get(key, f)
        if f.exists():
            got = json.loads(f.read_text(encoding="utf-8"))
            if [g["id"] for g in got] == [r["id"] for r in part]:
                for k, g in enumerate(got):
                    res[c0 + k] = g["text"]
                log.info("OCR %s: %d / %d from cache", name, c0 + len(part), len(recs))
                continue
        args = [(r["image"], lang, cfg.ocr_psm, tessdata) for r in part]
        texts = []
        with ThreadPoolExecutor(max(1, workers)) as ex:
            for k, t in enumerate(ex.map(_job, args), 1):
                texts.append(t)
                done_now += 1
                if k % 25 == 0 or k == len(args):
                    rate = done_now / max(time.time() - t0, 1e-6)
                    left = len(recs) - (c0 + k)
                    log.info("OCR %s: %d / %d  (%.1f img/s, ~%.0f min left)", name, c0 + k, len(recs), rate, left / rate / 60)
        f.write_text(json.dumps([{"id": r["id"], "text": t} for r, t in zip(part, texts)], ensure_ascii=False), encoding="utf-8")
        if store is not None:
            store.put(f, key)
        res[c0:c0 + len(part)] = texts
    return res
