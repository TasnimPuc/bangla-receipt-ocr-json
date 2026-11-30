"""Synthetic Bangla/English memos -> Tesseract ben+eng OCR (cached) -> rule parser, zero-shot LLMs and a LoRA
fine-tuned LLM (resumable) -> field / item / document scores on synthetic test (unseen fonts), CORD v2 and your own
photos -> .pth + report."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path

import pandas as pd
import torch

from . import evaluate, ocr, real, report, synth
from .config import Config
from .finetune import history
from .parse import extract_json, normalize, rules
from .prompts import messages, target

log = logging.getLogger("memo")


def _hf_token(cfg):
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(cfg.hf_token_secret)
    except Exception:
        return os.environ.get(cfg.hf_token_secret)


def _cached_preds(store, out, name, compute):
    """Model outputs per (model, test set) are cached locally and in the bucket -> a restart skips finished work."""
    f = Path(out) / "preds" / f"{name}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists() and store is not None:
        store.get(f"preds/{f.name}", f)
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    raw = compute()
    f.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    if store is not None:
        store.put(f, f"preds/{f.name}")
    return raw


def run(cfg: Config, llm_factory=None) -> dict:
    t0 = time.time()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    for noisy in ("httpx", "httpcore", "huggingface_hub", "urllib3", "filelock", "matplotlib", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    out = Path(cfg.work_dir)
    for d_ in ("figures", "model", "report", "tables"):
        (out / d_).mkdir(parents=True, exist_ok=True)
    store = None
    if cfg.project_id or cfg.local_store:
        from .store import make_store
        store = make_store(cfg)

    # %% Synthetic memos | Bangla / English cash memos and thermal receipts rendered with real Bangla fonts (test fonts are never used in training), with paper tint, rotation, blur, noise and JPEG artefacts. Ground-truth JSON is exact.
    # show: pd.DataFrame([dict(split=k, memos=len(v), bangla=sum(r["lang"] == "bn" for r in v), bangla_digits=sum(r["bn_digits"] for r in v)) for k, v in sets.items()])
    fonts = synth.get_fonts(cfg, out)
    sets = {"train": synth.generate(cfg.n_train, cfg.seed, fonts["train"], out / "img" / "train", "train"),
            "val": synth.generate(cfg.n_val, cfg.seed + 1, fonts["train"], out / "img" / "val", "val"),
            "test": synth.generate(cfg.n_test, cfg.seed + 2, fonts["test"], out / "img" / "test", "test")}
    report.samples([sets["test"][0]["image"], sets["test"][1]["image"]], out / "figures" / "samples.jpg")

    # %% OCR (Tesseract ben+eng, cached) | Parallel OCR of every memo; finished chunks go to the bucket, so a restart continues. Character error rate against the rendered text.
    # show: ocr_tab
    td = ocr.setup_tessdata(cfg, out)
    for k, v in sets.items():
        for r, t in zip(v, ocr.run_ocr(v, cfg, out, store, f"synth_{k}", td)):
            r["ocr"] = t
    ocr_tab = evaluate.ocr_cer_table(sets["test"], [r["ocr"] for r in sets["test"]])
    ocr_tab.to_csv(out / "tables" / "ocr_cer.csv", index=False)

    # %% Real receipts | CORD v2 test receipts (English, out of domain) and your own memo photos, if attached.
    # show: pd.DataFrame([dict(set=k, receipts=len(v), labelled=sum(r["gt"] is not None for r in v)) for k, v in real_sets.items()])
    real_sets = {}
    if cfg.use_cord:
        try:
            real_sets["cord"] = real.load_cord(cfg, out)
        except Exception as e:
            log.warning("CORD v2 unavailable (%s) - skipped", e)
    own = real.load_own(cfg)
    if own:
        real_sets["own"] = own
    for k, v in real_sets.items():
        for r, t in zip(v, ocr.run_ocr(v, cfg, out, store if k != "own" else None, k, td, "eng" if k == "cord" else None)):
            r["ocr"] = t

    # %% Rule-based parser | Regex + keyword rules (Bangla and English labels, Bangla digits and months) with qty × rate = amount repair: the baseline.
    # show: pd.DataFrame([res_rows[-1]])
    tests = {"synthetic (unseen fonts)": sets["test"], **{("CORD v2" if k == "cord" else "own photos"): v for k, v in real_sets.items()}}
    golds = {k: [normalize(r["gt"]) if k.startswith("synthetic") else r["gt"] for r in v] for k, v in tests.items()}
    preds = {}
    res_rows = []

    def score(model, tname, ps):
        g = golds[tname]
        keep = [i for i, x in enumerate(g) if x is not None]
        if not keep:
            return
        if tname == "CORD v2":
            ps = [real.cord_pred_view(p) for p in ps]
        s, per = evaluate.score_docs([ps[i] for i in keep], [g[i] for i in keep])
        res_rows.append(dict(model=model, test=tname, **s))
        preds[(model, tname)] = ps

    if "rules" in cfg.evaluate_models:
        for tname, recs in tests.items():
            score("Rules (regex)", tname, [rules(r["ocr"]) for r in recs])

    # %% LoRA fine-tune (resumable) | The small LLM learns OCR text → JSON from the synthetic training memos (their real OCR output, so it learns the OCR's mistakes); checkpoint every few steps.
    # show: history(out / "lora")
    adapter = None
    if "small+lora" in cfg.evaluate_models:
        from .finetune import train
        pairs = [dict(messages=messages(r["ocr"]), answer=target(normalize(r["gt"]))) for r in sets["train"] + sets["val"]]
        adapter = train(cfg, pairs, out / "lora", store)
        if adapter is None:
            return {"status": "paused: LoRA checkpoint saved to the bucket - Run All again to continue"}

    # %% LLM parsers | Zero-shot small LLM, the same model + LoRA, and a 7B model in 4-bit, on every test set (outputs cached in the bucket).
    # show: res.drop(columns=["n"]).round(3)
    if llm_factory is None:
        from .llm import HFChat

        def llm_factory(name):
            if name == "big":
                return HFChat(cfg.big_model, load_4bit=cfg.big_4bit, batch=cfg.gen_batch)
            return HFChat(cfg.small_model, adapter=str(adapter) if name == "small+lora" else None, batch=cfg.gen_batch)
    names = {"small": f"{cfg.small_model.split('/')[-1]} zero-shot", "small+lora": f"{cfg.small_model.split('/')[-1]} + LoRA",
             "big": f"{cfg.big_model.split('/')[-1]} zero-shot" + (" (4-bit)" if cfg.big_4bit else "")}
    for m in [x for x in cfg.evaluate_models if x != "rules"]:
        held = {}                                                  # model loaded only if some output is not cached
        for tname, recs in tests.items():
            def compute(recs=recs, m=m, held=held):
                if "llm" not in held:
                    held["llm"] = llm_factory(m)
                return held["llm"].generate([messages(r["ocr"]) for r in recs], max_new_tokens=cfg.max_new_tokens)
            fp = hashlib.sha1(json.dumps([names[m], cfg.lora_r, cfg.epochs, cfg.n_train, cfg.max_new_tokens, cfg.seed]
                                         + [r["ocr"] for r in recs], ensure_ascii=False).encode()).hexdigest()[:10]
            raw = _cached_preds(store, out, f"{m}_{tname.split()[0].lower()}_{fp}", compute)
            score(names[m], tname, [None if (j := extract_json(t)) is None else normalize(j) for t in raw])
        if "llm" in held:
            held["llm"].close()
    res = pd.DataFrame(res_rows)
    res.to_csv(out / "tables" / "results.csv", index=False)

    # %% Results | Field accuracy per model on the synthetic test set, the real receipts, and side-by-side examples.
    # show: res[["model", "test", "valid_json", "date", "total", "item_f1", "doc_exact"]].round(3)
    report.field_plot(res[res.test.str.startswith("synthetic")], out / "figures" / "field_accuracy.png")
    best = res[res.test.str.startswith("synthetic")].sort_values("doc_exact").iloc[-1]["model"]
    ex = []
    for r, p in list(zip(sets["test"], preds.get((best, "synthetic (unseen fonts)"), [])))[:3]:
        ex.append(dict(id=r["id"], ocr=r["ocr"][:400], predicted=json.dumps(p, ensure_ascii=False)[:600],
                       gold=json.dumps(normalize(r["gt"]), ensure_ascii=False)[:600]))
    examples = pd.DataFrame(ex)

    # %% Export + report | LoRA adapter as `.pth` (+ PEFT folder), tables and report; optional Hub upload; copy to the bucket.
    if adapter is not None:
        import shutil
        shutil.copy(out / "lora" / "bangla_memo_json_lora.pth", out / "model" / "bangla_memo_json_lora.pth")
        shutil.copytree(adapter, out / "model" / "adapter", dirs_exist_ok=True)
    s = dict(n_train=cfg.n_train, n_test=cfg.n_test, best_model=best, results=res.to_dict("records"),
             ocr_cer=float(ocr_tab.iloc[-1]["mean"]), device="cuda" if torch.cuda.is_available() else "cpu",
             runtime_min=round((time.time() - t0) / 60, 1), config=cfg.to_dict())
    (out / "metrics.json").write_text(json.dumps(s, indent=1, default=float), encoding="utf-8")
    report.history_plot(history(out / "lora"), out / "figures" / "lora_loss.png")
    report.build(out, s, ocr_tab, res, examples)
    import shutil
    for f in ("results.csv", "ocr_cer.csv"):
        shutil.copy(out / "tables" / f, out / "report" / f)
    tok_hf = _hf_token(cfg)
    if tok_hf and (cfg.hub_model_repo or cfg.hub_space_repo):
        from .hub import push_all
        s["hub"] = push_all(cfg, out, tok_hf)
    if store is not None:
        store.put_dir(out / "report", f"runs/{cfg.run_name}/report")
        for f in (out / "model").glob("*.pth"):
            store.put(f, f"runs/{cfg.run_name}/model/{f.name}")
    log.info("DONE in %.1f min | best on synthetic: %s", s["runtime_min"], best)
    return s
