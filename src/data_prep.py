"""Curate raw Amazon Reviews 2023 data into next-item recommendation splits.

Input  : a reviews JSONL(.gz) and a metadata JSONL(.gz) for one category, as published at
         https://amazon-reviews-2023.github.io/ (e.g. All_Beauty.jsonl.gz, meta_All_Beauty.jsonl.gz)
Output : data/processed/{items,train,val,test}.parquet + data/processed/curation_report.json

Curation steps (each is logged with row counts so the report shows what was dropped and why):
  1. drop items with no usable title; strip HTML / whitespace from item text
  2. keep positive interactions only (rating >= min_rating)
  3. drop exact duplicate (user, item) interactions, keeping the earliest
  4. iterative k-core filter: users and items with >= k interactions
  5. chronological leave-one-out split per user: last -> test, second-to-last -> val
"""
from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path

import pandas as pd

TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")


def clean_text(x) -> str:
    if isinstance(x, list):
        x = " ".join(str(v) for v in x)
    if not isinstance(x, str):
        return ""
    x = html.unescape(TAG_RE.sub(" ", x))
    return WS_RE.sub(" ", x).strip()


def item_text(row: pd.Series, max_chars: int = 600) -> str:
    parts = [clean_text(row.get("title")), clean_text(row.get("features")),
             clean_text(row.get("description"))]
    return " | ".join(p for p in parts if p)[:max_chars]


def k_core(df: pd.DataFrame, k: int) -> pd.DataFrame:
    while True:
        u = df.groupby("user_id")["item_id"].transform("size")
        i = df.groupby("item_id")["user_id"].transform("size")
        keep = (u >= k) & (i >= k)
        if keep.all():
            return df
        df = df[keep]


def build_query(history: list[str], n: int) -> str:
    return " ; ".join(history[-n:])


def curate(reviews: pd.DataFrame, meta: pd.DataFrame, min_rating: float = 4.0, k: int = 5,
           history_len: int = 5) -> tuple[dict[str, pd.DataFrame], dict]:
    report: dict = {"raw_reviews": len(reviews), "raw_items": len(meta)}

    meta = meta.rename(columns={"parent_asin": "item_id"})
    meta["title_clean"] = meta["title"].map(clean_text)
    meta = meta[meta["title_clean"].str.len() > 2].drop_duplicates("item_id")
    meta["text"] = meta.apply(item_text, axis=1)
    report["items_with_title"] = len(meta)

    df = reviews.rename(columns={"parent_asin": "item_id"})[["user_id", "item_id", "rating", "timestamp"]]
    df = df[df["item_id"].isin(meta["item_id"])]
    report["reviews_on_valid_items"] = len(df)
    df = df[df["rating"] >= min_rating]
    report["positive_reviews"] = len(df)
    df = df.sort_values("timestamp").drop_duplicates(["user_id", "item_id"], keep="first")
    report["deduplicated"] = len(df)
    df = k_core(df, k)
    report[f"after_{k}_core"] = len(df)
    report["users"] = int(df["user_id"].nunique())
    report["items"] = int(df["item_id"].nunique())

    items = meta[meta["item_id"].isin(df["item_id"])][["item_id", "title_clean", "text"]]
    title = dict(zip(items["item_id"], items["title_clean"]))

    rows = {"train": [], "val": [], "test": []}
    for user, g in df.sort_values("timestamp").groupby("user_id", sort=False):
        seq = g["item_id"].tolist()
        # every position with >=1 item of history becomes a training example, except the last two
        for t in range(1, len(seq)):
            split = "test" if t == len(seq) - 1 else "val" if t == len(seq) - 2 else "train"
            hist = seq[:t]
            rows[split].append({"user_id": user, "query": build_query([title[i] for i in hist], history_len),
                                "history": hist, "target": seq[t]})
    splits = {s: pd.DataFrame(r) for s, r in rows.items()}
    for s, d in splits.items():
        report[f"{s}_examples"] = len(d)
    splits["items"] = items.reset_index(drop=True)
    return splits, report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reviews", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--min-rating", type=float, default=4.0)
    ap.add_argument("--k-core", type=int, default=5)
    ap.add_argument("--history-len", type=int, default=5)
    a = ap.parse_args()

    reviews = pd.read_json(a.reviews, lines=True)
    meta = pd.read_json(a.meta, lines=True)
    splits, report = curate(reviews, meta, a.min_rating, a.k_core, a.history_len)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, d in splits.items():
        d.to_parquet(out / f"{name}.parquet", index=False)
    (out / "curation_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
