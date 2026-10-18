"""Offline smoke tests: synthetic data + a tiny randomly initialised BERT (no downloads needed)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml
from transformers import BertConfig, BertModel, BertTokenizer

from src.data_prep import clean_text, curate
from src.metrics import rank_metrics

ROOT = Path(__file__).resolve().parents[1]
WORDS = "cream serum shampoo lotion mask oil soap brush gel spray balm scrub toner powder".split()


def synthetic(n_users=40, n_items=20, seed=0):
    import random
    rnd = random.Random(seed)
    meta = [{"parent_asin": f"I{i}", "title": f"<b>{WORDS[i % len(WORDS)]}</b> {i}",
             "features": ["nice"], "description": ["good &amp; cheap"]} for i in range(n_items)]
    meta.append({"parent_asin": "NOTITLE", "title": None, "features": [], "description": []})
    reviews = []
    for u in range(n_users):
        for t, i in enumerate(rnd.sample(range(n_items), 8)):
            reviews.append({"user_id": f"U{u}", "parent_asin": f"I{i}",
                            "rating": rnd.choice([2, 4, 5, 5]), "timestamp": t})
    return pd.DataFrame(reviews), pd.DataFrame(meta)


def test_clean_text():
    assert clean_text("<p>a&amp;b</p>  c") == "a&b c"
    assert clean_text(["x", "y"]) == "x y"
    assert clean_text(None) == ""


def test_curate_splits_are_leave_one_out():
    reviews, meta = synthetic()
    splits, report = curate(reviews, meta, k=3)
    assert "NOTITLE" not in set(splits["items"]["item_id"])
    assert report["positive_reviews"] < report["reviews_on_valid_items"]
    assert splits["test"]["user_id"].is_unique
    for _, r in splits["test"].iterrows():
        assert r["target"] not in list(r["history"])


def test_rank_metrics():
    m = rank_metrics([["a", "b"], ["c", "d"]], ["b", "z"], k=10)
    assert m["recall@10"] == 0.5 and abs(m["mrr@10"] - 0.25) < 1e-9


@pytest.mark.slow
def test_train_and_evaluate_end_to_end(tmp_path):
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", ";", "|", "&", "nice", "good", "cheap"]
    vocab += WORDS + [str(i) for i in range(50)]
    (tmp_path / "vocab.txt").write_text("\n".join(vocab))
    model_dir = tmp_path / "tiny-bert"
    BertTokenizer(str(tmp_path / "vocab.txt")).save_pretrained(model_dir)
    BertModel(BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2,
                         num_attention_heads=2, intermediate_size=64)).save_pretrained(model_dir)

    reviews, meta = synthetic()
    splits, _ = curate(reviews, meta, k=3)
    data = tmp_path / "data"; data.mkdir()
    for n, d in splits.items():
        d.to_parquet(data / f"{n}.parquet", index=False)

    cfg = yaml.safe_load((ROOT / "configs/default.yaml").read_text())
    cfg.update(model_name=str(model_dir), data_dir=str(data), output_dir=str(tmp_path / "out"),
               batch_size=8, epochs=1, eval_examples=50, max_length=32)
    cfg_path = tmp_path / "cfg.yaml"; cfg_path.write_text(yaml.safe_dump(cfg))

    for mod in ("src.train", "src.evaluate"):
        subprocess.run([sys.executable, "-m", mod, "--config", str(cfg_path)],
                       cwd=tmp_path, check=True, env={**__import__("os").environ, "PYTHONPATH": str(ROOT)})
    res = json.loads((tmp_path / "results/test_metrics.json").read_text())
    assert set(res) == {"popularity", "base_encoder_zero_shot", "lora_fine_tuned"}
