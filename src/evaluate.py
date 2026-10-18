"""Test-set comparison: popularity baseline vs. base encoder (zero-shot) vs. LoRA-fine-tuned encoder.

    python -m src.evaluate --config configs/default.yaml
Writes results/test_metrics.json and results/test_metrics.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import yaml
from peft import PeftModel

from src.encoder import LoraEncoder
from src.metrics import popularity_ranking, rank_metrics
from src.train import evaluate_split


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    data, out = Path(cfg["data_dir"]), Path(cfg["output_dir"])
    items = pd.read_parquet(data / "items.parquet")
    train = pd.read_parquet(data / "train.parquet")
    test = pd.read_parquet(data / "test.parquet")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    results = {}
    hist = [list(h) for h in test["history"]]
    results["popularity"] = rank_metrics(popularity_ranking(train["target"].tolist(), hist),
                                         test["target"].tolist())

    base = LoraEncoder(cfg["model_name"], use_lora=False, max_length=cfg["max_length"]).to(device)
    results["base_encoder_zero_shot"] = evaluate_split(base, test, items)

    tuned = LoraEncoder(cfg["model_name"], use_lora=False, max_length=cfg["max_length"])
    tuned.model = PeftModel.from_pretrained(tuned.model, out / "adapter")
    results["lora_fine_tuned"] = evaluate_split(tuned.to(device), test, items)

    res_dir = Path("results"); res_dir.mkdir(exist_ok=True)
    (res_dir / "test_metrics.json").write_text(json.dumps(results, indent=2))
    lines = ["| model | Recall@10 | NDCG@10 | MRR@10 |", "|---|---|---|---|"]
    for name, m in results.items():
        lines.append(f"| {name} | {m['recall@10']:.4f} | {m['ndcg@10']:.4f} | {m['mrr@10']:.4f} |")
    (res_dir / "test_metrics.md").write_text("\n".join(lines) + f"\n\nTest users: {len(test):,}\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
