"""LoRA fine-tuning of a Hugging Face encoder for next-item retrieval.

Training signal: (user history text -> next item text) pairs with in-batch negatives (InfoNCE).
Only the LoRA adapter weights are trained; the base model stays frozen.
Model selection: best validation NDCG@10, checked after every epoch.

    python -m src.train --config configs/default.yaml
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from src.encoder import LoraEncoder, in_batch_contrastive_loss
from src.metrics import rank_metrics, retrieve


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def evaluate_split(enc: LoraEncoder, split: pd.DataFrame, items: pd.DataFrame, k: int = 10,
                   max_examples: int | None = None) -> dict[str, float]:
    if max_examples and len(split) > max_examples:
        split = split.sample(max_examples, random_state=0)
    item_emb = enc.encode(items["text"].tolist())
    q_emb = enc.encode(split["query"].tolist())
    ranked = retrieve(q_emb, item_emb, items["item_id"].tolist(),
                      [list(h) for h in split["history"]], k)
    return rank_metrics(ranked, split["target"].tolist(), k)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    set_seed(cfg["seed"])

    data = Path(cfg["data_dir"])
    items = pd.read_parquet(data / "items.parquet")
    train = pd.read_parquet(data / "train.parquet")
    val = pd.read_parquet(data / "val.parquet")
    text = dict(zip(items["item_id"], items["text"]))
    if cfg.get("max_train_examples"):
        train = train.sample(min(len(train), cfg["max_train_examples"]), random_state=cfg["seed"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = LoraEncoder(cfg["model_name"], cfg["lora"]["r"], cfg["lora"]["alpha"],
                      cfg["lora"]["dropout"], cfg["lora"]["target_modules"],
                      max_length=cfg["max_length"]).to(device)
    trainable, total = enc.trainable_parameters()
    print(f"trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    opt = torch.optim.AdamW([p for p in enc.parameters() if p.requires_grad], lr=cfg["lr"])
    out = Path(cfg["output_dir"]); out.mkdir(parents=True, exist_ok=True)
    history, best = [], -1.0

    base_val = evaluate_split(enc, val, items, max_examples=cfg["eval_examples"])
    print("epoch 0 (no training)", base_val)
    history.append({"epoch": 0, **base_val})

    bs = cfg["batch_size"]
    for epoch in range(1, cfg["epochs"] + 1):
        enc.train()
        train = train.sample(frac=1, random_state=cfg["seed"] + epoch)
        losses, t0 = [], time.time()
        for i in range(0, len(train) - bs + 1, bs):
            b = train.iloc[i:i + bs]
            # in-batch negatives break if one batch contains the same target twice; keep the first
            b = b.drop_duplicates("target")
            if len(b) < 2:
                continue
            q = enc(b["query"].tolist())
            d = enc([text[t] for t in b["target"]])
            loss = in_batch_contrastive_loss(q, d, cfg["temperature"])
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
        val_m = evaluate_split(enc, val, items, max_examples=cfg["eval_examples"])
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)) if losses else None,
               "seconds": round(time.time() - t0, 1), **val_m}
        history.append(row); print(row)
        if val_m["ndcg@10"] > best:
            best = val_m["ndcg@10"]
            enc.model.save_pretrained(out / "adapter")
            enc.tokenizer.save_pretrained(out / "adapter")

    (out / "train_history.json").write_text(json.dumps(history, indent=2))
    print(f"best val ndcg@10: {best:.4f}  -> adapter saved to {out / 'adapter'}")


if __name__ == "__main__":
    main()
