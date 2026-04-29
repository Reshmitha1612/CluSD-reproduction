# CluSD: Cluster-based Selective Dense Text Retrieval
### Reproduction of *"LSTM-based Selective Dense Text Retrieval Guided by Sparse Lexical Retrieval"*
> Yang et al., arXiv:2502.10639v1 — February 2025

---

## Team Members

| Name | Role |
|------|------|
| Durva Daga | Implementation, experiments, and evaluation |
| Ishika Pajankar |                |
| Kothagundlu Reshmitha |            |
| Saumya Singh |         |
| Algubelli Sreeja |         |

---

## Overview

This repository reproduces **CluSD**, a system that makes hybrid (sparse + dense) retrieval fast by selectively visiting only a small fraction of document embedding clusters, rather than comparing a query against all documents.

The core insight from the paper: sparse retrieval results are a strong signal for which dense embedding clusters are worth visiting. A two-stage selection process  first ranking clusters by overlap with sparse results, then using a lightweight LSTM to filter further — achieves retrieval quality close to full dense retrieval while visiting only ~15% of clusters.

---

## Repository Structure

```
CluSD-reproduction-MSMARCO-main/
│
├── main.py                  # End-to-end pipeline (data → train → evaluate)
├── requirements.txt         # All Python dependencies
│
├── notebooks/
│   └── demo.ipynb           # Google Colab-ready notebook (run this)
│
└── src/
    ├── utils.py             # Seed setting, OOM-safe BEIR dataset loader
    ├── sparse.py            # BM25 sparse retriever (SparseRetriever class)
    ├── embeddings.py        # Dense encoder using SimLM (DenseEncoder class)
    ├── clustering.py        # FAISS IVF clustering + inter-cluster graph (ClusterManager)
    ├── stage1.py            # Stage I: overlap-based cluster ranking
    ├── stage2_lstm.py       # Stage II: LSTM model, feature builder, trainer
    ├── baselines.py         # Dense-only, IVF, and reranking baselines
    ├── fusion.py            # Min-max normalization + linear score interpolation
    └── evaluation.py        # MRR@10, NDCG@10, Recall@1K metrics
```

---

## Setup and Execution

### Recommended: Google Colab

1. Upload this repository to your Google Drive or clone it in Colab.
2. Open `notebooks/demo.ipynb`.
3. Set **Runtime → Change runtime type → GPU** (T4 is sufficient).
4. Run all cells in order. The notebook downloads the MS MARCO dataset automatically via BEIR.

### Local / Script

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full pipeline
python main.py
```

The script downloads the dataset automatically on first run (into `./datasets/msmarco/`).

---

## Dataset

**Paper**: MS MARCO Passage v2.1 — 8.8 million passages, full BEIR benchmark  
**This reproduction**: First **100,000 passages** from MS MARCO, using the official `dev` query split

### Why a subset?
The full 8.8M-passage corpus requires ~27 GB of uncompressed float32 embeddings (768-dim × 8.8M), which exceeds Colab and Kaggle GPU memory limits. We use a 100K-document subset, which:
- Is downloaded automatically via the [BEIR benchmark toolkit](https://github.com/beir-cellar/beir) from the official TU Darmstadt server
- Preserves the same JSONL format, query structure, and qrel format as the full dataset
- Retains all qualitative trends the paper demonstrates (CluSD > IVF, LSTM > no-LSTM, overlap > centroid distance)

### Preprocessing
- Corpus streamed line-by-line from `corpus.jsonl` (OOM-safe)
- Document text = `title + " " + body` concatenated
- BM25 tokenization: whitespace split, lowercased
- Dense embeddings: mean-pooled SimLM token representations, L2-normalized via FAISS
- Fusion scores: per-query min-max normalization before linear interpolation (same as paper)

### Train / Test Split
- 150 queries randomly sampled for LSTM training (paper: 5,000)
- 150 queries held out for evaluation
- Only queries with at least one relevant document inside the 100K-doc corpus are kept

---

## Methodology

### Step 1 — Sparse Retrieval (`src/sparse.py`)
BM25 (`rank_bm25.BM25Okapi`) retrieves the top-1,000 documents per query. This plays the role of SPLADE-HT1 from the paper — both are lexical retrievers that return a ranked list used to seed the cluster selection process. BM25 requires no training or GPU.

### Step 2a — IVF Clustering (`src/clustering.py`)
All document embeddings are clustered into `N = max(100, corpus_size // 1000)` clusters (100 for our 100K corpus) using FAISS `IndexIVFFlat` with inner-product metric, identical to the K-means approach described in Section 2 of the paper. `ClusterManager` stores:
- Centroid matrix — shape `(N, 768)`
- `cluster_to_docs` — mapping from cluster id → list of member doc indices
- Inter-cluster neighbor graph — top-128 nearest clusters per centroid (by inner product), used as the inter-cluster similarity feature in the LSTM

### Step 2b — Stage I: Overlap-Based Ranking (`src/stage1.py`)
Implements Section 2.2 of the paper exactly. For each cluster `Ci` and each sparse result position bin `Bj`, compute:

- **P(Ci, Bj)** = `|Ci ∩ Bj|` — count of documents in cluster `Ci` that appear in sparse bin `Bj`
- **Q(Ci, Bj)** = mean normalized sparse score of documents in `Ci ∩ Bj`

Six bins are used with boundaries `[10, 25, 50, 100, 200, 1000]`, matching the paper's bin structure for `k=1000` sparse results.

Clusters are sorted by the tuple `(P[B1], P[B2], ..., P[B6], centroid_query_sim)` — a lexicographic multikey sort, with centroid distance as the final tiebreaker. The top-32 clusters are passed to Stage II.

### Step 2c — Stage II: LSTM Selection (`src/stage2_lstm.py`)
A single-layer LSTM (hidden size 32, matching the paper) processes the 32 Stage I clusters as a sequence. For each cluster it outputs a logit; after sigmoid, clusters with score ≥ θ (default θ=0.05) are selected.

**Feature vector per cluster (19 dimensions total):**

| Group | Dim | Description |
|-------|-----|-------------|
| Query-cluster similarity | 1 | `dot(q_emb, centroid_i)` |
| Inter-cluster similarity | 6 | `AvgDist(Ci, Aj)` — mean centroid sim to each of 6 consecutive cluster bins |
| Count overlap P | 6 | `\|Ci ∩ Bj\|` for 6 sparse position bins |
| Score overlap Q | 6 | Mean normalized sparse score of `Ci ∩ Bj` for 6 bins |

Features are z-score normalized per query before input to the LSTM.

**Training labels**: A cluster is marked positive if it contains any of the top-10 documents returned by full brute-force dense retrieval — exactly as specified in Section 2.3 of the paper.

**Loss**: `BCEWithLogitsLoss` with `pos_weight` set to the negative/positive class ratio, to correct for the severe class imbalance (most clusters are negative). Adam optimizer, lr=1e-3, 100 epochs.

### Step 3 — Score Fusion (`src/fusion.py`)

```
score(d) = α × sparse_norm(d) + (1 − α) × dense_norm(d)
```

Both score lists are min-max normalized per query before fusion. We sweep α ∈ {0.05, 0.25, 0.50, 0.75} to analyse sensitivity to the sparse/dense weighting (the paper reports α=0.5 as default for SPLADE-style models).

---

## Results

All experiments run on the 100K MS MARCO subset with 150 test queries.

### Alpha = 0.05 (Dense-dominated — closest to paper's best setting)

| Method | MRR@10 | NDCG@10 | Recall@1K | Clusters Visited |
|--------|--------|---------|-----------|-----------------|
| Sparse (BM25) | 0.1947 | 0.2324 | 0.8824 | — |
| Dense (full) | 0.4888 | 0.5427 | 0.9412 | — |
| ▲ S+D Full (Oracle) | 0.4839 | 0.5386 | 0.9412 | — |
| IVF Baseline | 0.4030 | 0.4613 | 0.8235 | — |
| Rerank Baseline | 0.3500 | 0.4234 | 0.8824 | — |
| **CluSD (Ours)** | **0.4226** | **0.4907** | **0.8824** | **15.4 / 100** |

### Alpha Sensitivity

| α | CluSD MRR@10 | S+D Full MRR@10 | IVF MRR@10 | CluSD NDCG@10 |
|---|-------------|-----------------|------------|---------------|
| 0.05 | **0.4226** | 0.4839 | 0.4030 | **0.4907** |
| 0.25 | 0.3363 | 0.4359 | 0.2977 | 0.4257 |
| 0.50 | 0.2206 | 0.3385 | 0.2162 | 0.2811 |
| 0.75 | 0.2162 | 0.2374 | 0.2118 | 0.2761 |

### Paper Reference (Table 1, RetroMAE + SPLADE-HT1, full 8.8M corpus)

| Method | MRR@10 | NDCG@10 | Latency | %D |
|--------|--------|---------|---------|-----|
| S+D Full (Oracle) | 0.425 | 0.740 | 1705 ms | 100% |
| S+IVF 5% | 0.394 | 0.687 | 80 ms | 5% |
| **S+CluSD** | **0.426** | **0.744** | **44 ms** | **0.3%** |

### Key Findings

1. **CluSD consistently beats the IVF baseline** at every alpha value, confirming the paper's claim that overlap-guided cluster selection is superior to naive centroid-distance selection.

2. **CluSD visits only 15.4 out of 100 clusters** (15.4%) on average, while achieving MRR@10 of 0.4226 compared to the IVF baseline's 0.4030 — a gain of +0.019 with fewer cluster visits.

3. **At α=0.05**, CluSD comes within 0.061 MRR@10 of the oracle full fusion (0.4226 vs 0.4839), demonstrating that selective cluster retrieval recovers most of the dense quality at a fraction of the cost.

4. **Alpha sensitivity**: The system is most effective at low alpha (dense-dominated fusion), matching the paper's observation that dense retrieval carries more signal than BM25 on MS MARCO.

---

## Implementation Notes

| Aspect | Paper | This Reproduction |
|--------|-------|-------------------|
| Sparse retriever | SPLADE-HT1 (learned) | BM25 — no training needed |
| Dense encoder | RetroMAE / SimLM (full fine-tuned) | `intfloat/simlm-base-msmarco-finetuned` |
| Corpus size | 8.8M passages | 100K passages |
| N clusters | 8,192 | 100 (`corpus_size // 1000`) |
| Train queries | 5,000 | 150 |
| LSTM hidden dim | 32 | **32 — identical** |
| Feature dim | 19 (1+6+6+6) | **19 — identical** |
| LSTM epochs | 150 | 100 |
| Feature normalization | Not specified | Z-score per query |
| Class imbalance | Not specified | `pos_weight` in BCEWithLogitsLoss |

No official code was released with the paper. This is an independent implementation following the paper's algorithmic descriptions in Sections 2.1–2.3.

---

## References

1. Yang et al. "LSTM-based Selective Dense Text Retrieval Guided by Sparse Lexical Retrieval." arXiv:2502.10639, 2025.
2. Johnson et al. "Billion-scale similarity search with GPUs." IEEE Trans. Big Data 7(3), 2019 — FAISS.
3. Thakur et al. "BEIR: A Heterogeneous Benchmark for Zero-Shot Evaluation of IR Models." NeurIPS 2021.
4. Wang et al. "SimLM: Pre-training with Representation Bottleneck for Dense Passage Retrieval." ACL 2023.
5. Robertson & Zaragoza. "The Probabilistic Relevance Framework: BM25 and Beyond." FnTIR 3, 2009.
6. Kulkarni et al. "Lexically-accelerated Dense Retrieval." SIGIR 2023 — LADR baseline.
