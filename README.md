# LoRA fine-tuning of a Hugging Face encoder for product recommendation

Next-item recommendation framed as text retrieval: given the titles of the last products a customer
liked, retrieve the product they engage with next. A pretrained sentence encoder is adapted to this task
with **LoRA** (only ~0.5% of parameters trained), and compared against a popularity baseline and the
same encoder used zero-shot.

This is a public-data version of the kind of work I do professionally (LoRA-fine-tuned NLP models for
recommendation, built on heavily curated raw data). No employer code or data is used here.

## Why this setup

- **Text-based retrieval instead of ID embeddings**: new products with no interaction history can still
  be recommended (cold start), and the same index serves search-like queries.
- **LoRA instead of full fine-tuning**: small adapters (a few MB) per domain or client, cheap to train,
  the frozen base model can be shared across adapters in serving.
- **In-batch negatives (InfoNCE)**: no hand-built negative sampling; batch size controls difficulty.

## Data and curation

[Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) (McAuley Lab), one category
(e.g. *All Beauty*). Curation is done in `src/data_prep.py` and every step is counted in
`data/processed/curation_report.json`:

1. drop items without a usable title, strip HTML and normalise whitespace in item text
2. keep positive interactions (rating ≥ 4)
3. remove duplicate user–item interactions (keep earliest)
4. iterative 5-core filter on users and items
5. chronological leave-one-out split: each user's last item is test, second-to-last is validation

Items already in a user's history are excluded at ranking time, so the model is never rewarded for
recommending something the user already bought.

## Run it

```bash
pip install -r requirements.txt

# 1. download one category from https://amazon-reviews-2023.github.io/ into data/raw/
python -m src.data_prep --reviews data/raw/All_Beauty.jsonl.gz --meta data/raw/meta_All_Beauty.jsonl.gz

# 2. fine-tune (GPU recommended; a free Colab T4 is enough for MiniLM)
python -m src.train --config configs/default.yaml

# 3. compare on the held-out test set
python -m src.evaluate --config configs/default.yaml

# tests (offline, use a tiny random BERT; no download needed)
pytest -q
```

## Results

Test set, leave-one-out, ranking over the full item catalogue:

<!-- filled in from results/test_metrics.md after running step 3 -->
| model | Recall@10 | NDCG@10 | MRR@10 |
|---|---|---|---|
| popularity | – | – | – |
| base encoder (zero-shot) | – | – | – |
| LoRA fine-tuned | – | – | – |

Per-epoch validation metrics and loss are in `outputs/*/train_history.json`.

## Repository layout

```
src/data_prep.py   curation and leave-one-out splits
src/encoder.py     mean-pooled bi-encoder with LoRA adapters, InfoNCE loss
src/train.py       training loop, per-epoch validation, best-adapter checkpointing
src/evaluate.py    popularity vs zero-shot vs LoRA on the test set
src/metrics.py     Recall / NDCG / MRR @k, retrieval with history exclusion
configs/           hyperparameters
tests/             unit tests and an end-to-end smoke run
```

## Limitations and next steps

- Query is a plain concatenation of recent titles; ratings, recency and review text are not yet used.
- Exact search over the catalogue; for large catalogues an ANN index (FAISS, pgvector) is the next step.
- Leave-one-out is optimistic compared with a strict global time split; worth adding as a second protocol.
