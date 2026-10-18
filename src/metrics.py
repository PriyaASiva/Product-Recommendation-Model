"""Ranking metrics and retrieval evaluation for next-item recommendation."""
from __future__ import annotations

import math

import numpy as np
import torch


def rank_metrics(ranked: list[list[str]], targets: list[str], k: int = 10) -> dict[str, float]:
    recall, ndcg, mrr = [], [], []
    for r, t in zip(ranked, targets):
        top = r[:k]
        if t in top:
            pos = top.index(t)
            recall.append(1.0)
            ndcg.append(1.0 / math.log2(pos + 2))
            mrr.append(1.0 / (pos + 1))
        else:
            recall.append(0.0); ndcg.append(0.0); mrr.append(0.0)
    return {f"recall@{k}": float(np.mean(recall)), f"ndcg@{k}": float(np.mean(ndcg)),
            f"mrr@{k}": float(np.mean(mrr)), "n": len(targets)}


def retrieve(query_emb: torch.Tensor, item_emb: torch.Tensor, item_ids: list[str],
             exclude: list[list[str]], k: int = 10) -> list[list[str]]:
    """Top-k items by cosine similarity, excluding items already in the user's history."""
    index = {iid: j for j, iid in enumerate(item_ids)}
    scores = query_emb @ item_emb.T
    for row, hist in enumerate(exclude):
        cols = [index[i] for i in hist if i in index]
        if cols:
            scores[row, cols] = -float("inf")
    top = scores.topk(min(k, len(item_ids)), dim=1).indices.tolist()
    return [[item_ids[j] for j in row] for row in top]


def popularity_ranking(train_targets: list[str], exclude: list[list[str]], k: int = 10) -> list[list[str]]:
    counts: dict[str, int] = {}
    for t in train_targets:
        counts[t] = counts.get(t, 0) + 1
    order = sorted(counts, key=counts.get, reverse=True)
    out = []
    for hist in exclude:
        h = set(hist)
        out.append([i for i in order if i not in h][:k])
    return out
