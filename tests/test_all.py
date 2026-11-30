"""Generator consistency, normalisation (Bangla digits / months), JSON extraction, rule parser, scoring, Tesseract
(if installed with ben data), LoRA fine-tune + exact resume on a tiny random Qwen2, and the whole pipeline / notebook
with a scripted LLM. Fonts are downloaded from Google Fonts once per session."""
import json
import random
import shutil
from pathlib import Path

import pytest

from src.config import Config


def _cfg(tmp, **kw):
    base = dict(work_dir=str(tmp / "o"), n_train=24, n_val=6, n_test=10, use_cord=False, own_dirs=[str(tmp / "own")],
                ocr_workers=1, ocr_chunk=8, epochs=1, batch_size=2, grad_accum=1, max_len=768, ckpt_every=2,
                gen_batch=4, max_new_tokens=32, evaluate_models=("rules", "small", "small+lora"), local_store=str(tmp / "bucket"))
    base.update(kw)
    return Config(**base)


@pytest.fixture(scope="session")
def fonts(tmp_path_factory):
    from src.synth import get_fonts
    return get_fonts(Config(), tmp_path_factory.mktemp("fonts"))


@pytest.fixture(scope="session")
def tiny_model(tmp_path_factory):
    """Tiny Qwen2 + byte-level BPE tokenizer with a ChatML template (no downloads)."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    from src.prompts import SYSTEM
    from src.synth import ITEMS_BN, SHOP_A, SHOP_B
    d = tmp_path_factory.mktemp("tiny")
    corpus = [SYSTEM] + [" ".join(x[0] for x in ITEMS_BN)] + SHOP_A + SHOP_B + ["0123456789 ০১২৩৪৫৬৭৮৯ {}[]\":,"]
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=600, special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
                                                       initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|im_end|>", pad_token="<|endoftext|>")
    tok.chat_template = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
                         "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
    tok.save_pretrained(d)
    m = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                     num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                                     eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id))
    m.save_pretrained(d)
    return str(d)


def test_generator_is_consistent(tmp_path, fonts):
    from src import synth
    for i in range(200):
        doc = synth.make_doc(random.Random(i))
        g = doc["gt"]
        assert all(abs(it["qty"] * it["unit_price"] - it["amount"]) < 1e-6 for it in g["items"])
        sub = sum(it["amount"] for it in g["items"])
        assert abs(sub - (g["discount"] or 0) + (g["vat"] or 0) - g["total"]) < 1e-6
    recs = synth.generate(3, 1, fonts["train"], tmp_path, "x")
    again = synth.generate(3, 1, fonts["train"], tmp_path / "b", "x")
    assert [r["gt"] for r in recs] == [r["gt"] for r in again]                    # deterministic
    from PIL import Image
    assert Image.open(recs[0]["image"]).size[0] > 500 and recs[0]["gt"]["shop"] in recs[0]["text"]


def test_normalisation_and_json_extraction():
    from src.parse import extract_json, norm_date, norm_phone, normalize, to_num
    assert norm_date("১২/০৩/২০২৪") == "2024-03-12" and norm_date("5 মার্চ ২০২৫") == "2025-03-05"
    assert norm_date("07.11.23") == "2023-11-07" and norm_date("2026-01-09") == "2026-01-09" and norm_date("3 Nov 2024") == "2024-11-03"
    assert to_num("৳ ১,২৫০.৫০") == 1250.5 and to_num("Tk 75,000") == 75000 and to_num(None) is None
    assert norm_phone("০১৭১১-২৩৪৫৬৭") == "01711234567" and norm_phone("+8801711234567") == "01711234567"
    j = extract_json('Here:\n```json\n{"shop": "নিউ স্টোর", "items": [{"name": "চাল", "qty": "২", "amount": 150,},], "total": "১৫০"}\n```')
    n = normalize(j)
    assert n["items"][0]["qty"] == 2 and n["total"] == 150 and n["date"] is None
    assert extract_json("no json here") is None


def test_rules_on_clean_text_and_scoring(tmp_path, fonts):
    from src import synth
    from src.evaluate import score_docs
    from src.parse import _fix, normalize, rules
    assert _fix(1.5, 295.5, 44325) == (1.5, 295.5, 443.25)
    recs = synth.generate(40, 3, fonts["train"], tmp_path, "r")
    golds = [normalize(r["gt"]) for r in recs]
    s, per = score_docs([rules(r["text"]) for r in recs], golds)                    # perfect OCR -> rules nearly perfect
    assert s["total"] >= 0.95 and s["date"] >= 0.95 and s["item_f1"] >= 0.9 and s["phone"] >= 0.95, s
    perfect, _ = score_docs(golds, golds)
    assert perfect["doc_exact"] == 1.0 and perfect["item_f1"] == 1.0
    bad, _ = score_docs([None] * len(golds), golds)
    assert bad["valid_json"] == 0 and bad["item_recall"] == 0


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract not installed")
def test_tesseract_ocr(tmp_path, fonts):
    from src import ocr, synth
    from src.evaluate import cer
    try:
        td = ocr.setup_tessdata(Config(), tmp_path)
    except Exception as e:
        pytest.skip(f"tessdata download unavailable: {e}")
    recs = synth.generate(2, 5, fonts["test"], tmp_path / "i", "o")
    texts = ocr.run_ocr(recs, _cfg(tmp_path), tmp_path, None, "t", td)
    assert all(cer(t, r["text"]) < 0.5 for t, r in zip(texts, recs)), texts


def test_lora_finetune_resume(tmp_path, tiny_model, fonts):
    from src import synth
    from src.finetune import history, train
    from src.llm import HFChat
    from src.parse import normalize
    from src.prompts import messages, target
    from src.store import LocalStore
    cfg = _cfg(tmp_path, small_model=tiny_model)
    recs = synth.generate(30, 9, fonts["train"], tmp_path / "i", "f")
    pairs = [dict(messages=messages(r["text"]), answer=target(normalize(r["gt"]))) for r in recs]
    store = LocalStore(tmp_path / "bucket", "t")
    cfg.stop_after_steps = 2
    assert train(cfg, pairs, tmp_path / "s1", store) is None
    cfg.stop_after_steps = 0
    ad = train(cfg, pairs, tmp_path / "s2", store)
    h = history(tmp_path / "s2")
    assert "checkpoint" in set(h.source) and (tmp_path / "s2" / "bangla_memo_json_lora.pth").exists()
    out = HFChat(tiny_model, adapter=str(ad), batch=2).generate([messages("মোট 100")] * 2, max_new_tokens=4)
    assert len(out) == 2


@pytest.mark.parametrize("mode", ["run", "notebook"])
def test_pipeline(tmp_path, tiny_model, fonts, monkeypatch, mode):
    from src import ocr, synth
    from src.llm import FakeLLM
    from src.parse import rules
    texts = {}
    real_gen = synth.generate

    def gen(*a, **k):                                                # remember the rendered text as "perfect OCR"
        recs = real_gen(*a, **k)
        texts.update({r["image"]: r["text"] for r in recs})
        return recs
    monkeypatch.setattr(synth, "generate", gen)
    monkeypatch.setattr(synth, "get_fonts", lambda cfg, out: fonts)
    monkeypatch.setattr(ocr, "setup_tessdata", lambda cfg, out: None)
    monkeypatch.setattr(ocr, "_job", lambda a: texts.get(a[0], "মোট ১০০"))
    own = tmp_path / "own"
    own.mkdir()
    o = synth.generate(2, 77, fonts["test"], own, "mine")
    (own / "mine_00000.json").write_text(json.dumps(o[0]["gt"], ensure_ascii=False), encoding="utf-8")
    texts.update({str(own / Path(r["image"]).name): r["text"] for r in o})
    cfg = _cfg(tmp_path, small_model=tiny_model)
    fac = lambda name: FakeLLM(lambda t: json.dumps(rules(t), ensure_ascii=False) if name != "small" else "not json")
    if mode == "run":
        from src.pipeline import run
        s = run(cfg, llm_factory=fac)
    else:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
        from nbsteps import exec_steps
        s = exec_steps(Path(__file__).resolve().parents[1] / "src" / "pipeline.py", cfg, llm_factory=fac)["result"]
    import pandas as pd
    res = pd.DataFrame(s["results"]).set_index(["model", "test"])
    assert res.loc[("Rules (regex)", "synthetic (unseen fonts)"), "total"] >= 0.9
    zs = [m for m, t in res.index if m.endswith("zero-shot") and t.startswith("synthetic")]
    assert len(zs) == 1 and res.loc[(zs[0], "synthetic (unseen fonts)"), "valid_json"] == 0
    lora = [m for m, t in res.index if m.endswith("+ LoRA") and t.startswith("synthetic")]
    assert res.loc[(lora[0], "synthetic (unseen fonts)"), "total"] >= 0.9
    assert ("Rules (regex)", "own photos") in res.index and res.loc[("Rules (regex)", "own photos"), "n"] == 1
    out = Path(cfg.work_dir)
    for f in ("model/bangla_memo_json_lora.pth", "model/adapter/adapter_config.json", "report/REPORT.md",
              "report/figures/samples.jpg", "report/figures/field_accuracy.png"):
        assert (out / f).exists(), f
    assert "mine_" not in (out / "report" / "REPORT.md").read_text(encoding="utf-8")   # own photos never in the report
