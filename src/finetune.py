"""LoRA supervised fine-tuning of the small model on synthetic memos: OCR text -> gold JSON.
The prompt is exactly the inference prompt; loss only on the answer tokens. The full training state is written
to the bucket every `ckpt_every` optimizer steps, so a stopped session resumes mid-epoch."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .llm import _dtype_kw

log = logging.getLogger(__name__)
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def encode(tok, msgs, answer, max_len):
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": answer}], tokenize=False)
    if not full.startswith(prompt):
        full = prompt + answer + (tok.eos_token or "")
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"][:max_len]
    labels = [-100] * min(len(p_ids), len(f_ids)) + f_ids[len(p_ids):]
    return f_ids, labels[:len(f_ids)]


def _collate(batch, pad_id):
    L = max(len(x) for x, _ in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), L), -100, dtype=torch.long)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        ids[i, :len(x)], lab[i, :len(y)], att[i, :len(x)] = torch.tensor(x), torch.tensor(y), 1
    return ids, att, lab


def _loss(model, ids, att, lab):
    """Causal-LM loss computed only at answer positions. The full [batch, seq, 152k-vocab] logits tensor (several GB
    in fp32 for the long schema prompt) is never built: lm_head runs only on the hidden states whose next token is
    part of the SQL answer. Same value as the HF loss (mean over non-masked tokens)."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    h = base.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
    tgt = lab[:, 1:]
    m = tgt != -100
    logits = base.lm_head(h[:, :-1][m]).float()
    return torch.nn.functional.cross_entropy(logits, tgt[m])


def _save(path, obj):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def train(cfg, pairs, out_dir: Path, store=None):
    """pairs: [{"messages": [...], "answer": str}] -> adapter dir, or None when paused (stop_after_steps)."""
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import AutoModelForCausalLM, AutoTokenizer
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cuda = torch.cuda.is_available()
    dev = torch.device("cuda" if cuda else "cpu")
    torch.manual_seed(cfg.seed)
    tok = AutoTokenizer.from_pretrained(cfg.small_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(cfg.small_model, **_dtype_kw(torch.float16 if cuda else torch.float32))
    model.to(dev)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False
    names = {n.split(".")[-1] for n, _ in model.named_modules()}
    lcfg = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout, task_type="CAUSAL_LM",
                      target_modules=[t for t in TARGETS if t in names])
    model = get_peft_model(model, lcfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    data = [encode(tok, p["messages"], p["answer"], cfg.max_len) for p in pairs]
    rng = np.random.default_rng(cfg.seed)
    n_val = max(8, len(data) // 33)
    order = rng.permutation(len(data))
    val, trn = [data[i] for i in order[:n_val]], [data[i] for i in order[n_val:]]
    per_epoch = math.ceil(len(trn) / cfg.batch_size)
    total = math.ceil(cfg.epochs * per_epoch / cfg.grad_accum)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler(enabled=cuda)
    fp = hashlib.sha1(json.dumps(dict(m=cfg.small_model, r=cfg.lora_r, a=cfg.lora_alpha, lr=cfg.lr, bs=cfg.batch_size,
                                      ga=cfg.grad_accum, e=cfg.epochs, n=len(pairs), s=cfg.seed, L=cfg.max_len,
                                      h=hashlib.sha1("".join(p["answer"] for p in pairs).encode()).hexdigest()[:8]),
                                 sort_keys=True).encode()).hexdigest()[:8]
    key = f"ckpt/{cfg.run_name}-lora-{fp}/last.pt"
    local = out_dir / "last.pt"
    step, hist = 0, []
    if not local.exists() and store is not None and store.get(key, local):
        log.info("RESUME: LoRA checkpoint downloaded from %s", store.uri(key))
    if local.exists():
        ck = torch.load(local, map_location=dev, weights_only=False)
        set_peft_model_state_dict(model, ck["adapter"])
        opt.load_state_dict(ck["optim"]); scaler.load_state_dict(ck["scaler"])
        step, hist = ck["step"], ck["history"]
        log.info("loaded checkpoint: %d of %d optimizer steps done", step, total)
    for h in hist:
        h["source"] = "checkpoint"

    def lr_at(s):
        w = max(1, int(0.03 * total))
        return cfg.lr * (s / w if s < w else 0.5 * (1 + math.cos(math.pi * (s - w) / max(total - w, 1))))

    @torch.no_grad()
    def val_loss():
        model.eval()
        tot, n = 0.0, 0
        for b in range(0, len(val), cfg.batch_size):
            ids, att, lab = (t.to(dev) for t in _collate(val[b:b + cfg.batch_size], tok.pad_token_id))
            with torch.autocast(dev.type, dtype=torch.float16, enabled=cuda):
                tot += _loss(model, ids, att, lab).item(); n += 1
        model.train()
        return tot / max(n, 1)

    batches = []                                                  # deterministic micro-batch plan for all epochs
    for ep in range(cfg.epochs):
        perm = np.random.default_rng(cfg.seed + ep).permutation(len(trn))
        batches += [perm[i:i + cfg.batch_size] for i in range(0, len(perm), cfg.batch_size)]
    model.train()
    t0, run_loss, k, done_here = time.time(), 0.0, 0, 0
    for mb in range(step * cfg.grad_accum, len(batches)):
        ids, att, lab = (t.to(dev) for t in _collate([trn[i] for i in batches[mb]], tok.pad_token_id))
        with torch.autocast(dev.type, dtype=torch.float16, enabled=cuda):
            loss = _loss(model, ids, att, lab) / cfg.grad_accum
        scaler.scale(loss).backward()
        run_loss += loss.item(); k += 1
        if (mb + 1) % cfg.grad_accum and mb + 1 < len(batches):
            continue
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        step += 1
        done_here += 1
        stop = bool(cfg.stop_after_steps) and done_here >= cfg.stop_after_steps and step < total
        if step % cfg.ckpt_every == 0 or step == total or stop:
            row = dict(step=step, epoch=round(mb / per_epoch, 2), train_loss=run_loss * cfg.grad_accum / max(k, 1),
                       val_loss=val_loss(), sec=round(time.time() - t0, 1), source="this session")
            hist.append(row); run_loss, k, t0 = 0.0, 0, time.time()
            log.info("LoRA step %d/%d train %.4f val %.4f", step, total, row["train_loss"], row["val_loss"])
            _save(local, dict(step=step, adapter=get_peft_model_state_dict(model), optim=opt.state_dict(),
                              scaler=scaler.state_dict(), history=hist))
            if store is not None:
                store.put(local, key)
        if stop:
            pd.DataFrame(hist).to_csv(out_dir / "history.csv", index=False)
            log.info("paused after %d steps this session (%d/%d); run again to continue", done_here, step, total)
            return None
    pd.DataFrame(hist).to_csv(out_dir / "history.csv", index=False)
    ad = out_dir / "adapter"
    model.save_pretrained(ad)
    tok.save_pretrained(ad)
    torch.save({"adapter": {k: v.cpu() for k, v in get_peft_model_state_dict(model).items()}, "base_model": cfg.small_model,
                "lora": dict(r=cfg.lora_r, alpha=cfg.lora_alpha, targets=sorted(lcfg.target_modules)), "steps": step},
               out_dir / "bangla_memo_json_lora.pth")
    del model
    if cuda:
        torch.cuda.empty_cache()
    return ad


def history(out_dir) -> pd.DataFrame:
    f = Path(out_dir) / "history.csv"
    return pd.read_csv(f) if f.exists() else pd.DataFrame({"info": ["no training history yet"]})
