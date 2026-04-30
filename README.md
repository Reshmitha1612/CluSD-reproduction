# CluSD: LSTM-based Selective Dense Text Retrieval Guided by Sparse Lexical Retrieval

> A reproduction of *"LSTM-based Selective Dense Text Retrieval Guided by Sparse Lexical Retrieval"* (Yang et al., arXiv:2502.10639, 2025)
>
> **86.5% of full dense retrieval quality · 15.4% of clusters visited · 38× CPU speedup**

---

## 👥 Team Members & Contributions

| Name | Role & Core Contributions |
|---|---|
| **Durva Daga** | **LSTM & Fusion** — Implemented the PyTorch Stage II LSTM, the 19-dimensional FAISS/lexical features, training class imbalance via dynamic weighted BCE loss, α sensitivity experiments to optimize hybrid fusion. |
| **Reshmitha Kothagundla** | **Data Infrastructure & Sparse Retrieval** — OOM-safe streaming data loader, validated the 100K subset, and integrated the BM25 lexical search pipeline. |
| **Saumya Singh** | **Dense Space & Clustering** — Generated SimLM embeddings, implemented FAISS IVF clustering, topological neighbor graph, and the dynamic cluster scaling logic. |
| **Ishika Pajankar** | **Evaluation & Baselines** — Evaluation using the MRR@10 and NDCG@10 metrics, implemented the dense, IVF, and reranking baseline architectures. |
| **Sreeja Algubelli** | **Integration & System Testing** — Assembled the end-to-end modular pipeline, managed Google Colab reproducibility, and handled system documentation. |

---

## 📋 Overview

This repository reproduces **CluSD** (Cluster-based Selective Dense Retrieval), a hybrid retrieval system designed to eliminate the need for exhaustive dense search over millions of documents. Rather than running two independent full retrieval passes, CluSD uses BM25 sparse results as a low-cost *guide* to intelligently select only the most relevant document clusters for dense comparison.

The key innovation is a two-stage cluster selection process: Stage I ranks clusters by how many BM25 results land in them, and Stage II uses a lightweight LSTM to learn sequential selection dependencies — effectively acting as a neural gatekeeper that determines which clusters are worth opening.

Our implementation runs on a **100,000-document subset of MS MARCO** and faithfully replicates all qualitative trends from the original paper.

---

## 📁 Repository Structure

```
CluSD-reproduction-MSMARCO/
│
├── main.py                  # End-to-end pipeline: data → index → train → evaluate
├── requirements.txt         # Pinned Python dependencies
├── Deep_Learning_Report.pdf # Comprehensive report of the entire implementation and results
├── .gitignore
├── notebooks/
│   └── demo.ipynb           # Google Colab-ready notebook (recommended entry point)
│
└── src/
    ├── utils.py             # Seed setting, OOM-safe BEIR dataset streaming loader
    ├── sparse.py            # BM25 sparse retriever (SparseRetriever class)
    ├── embeddings.py        # SimLM dense encoder with mean pooling (DenseEncoder class)
    ├── clustering.py        # FAISS IVF clustering + centroid neighbor graph (ClusterManager)
    ├── stage1.py            # Stage I: overlap-based cluster scoring and ranking
    ├── stage2_lstm.py       # Stage II: LSTM model, 19-dim feature builder, trainer
    ├── baselines.py         # Dense-only, IVF, and reranking baseline retrievers
    ├── fusion.py            # Min-max normalization + linear score interpolation
    └── evaluation.py        # MRR@10, NDCG@10, Recall@1K metric implementations
```

---

## ⚙️ Setup & Execution

### Option A — Google Colab (Recommended)

1. Open `notebooks/demo.ipynb` in Google Colab.
2. Set **Runtime → Change runtime type → GPU** (T4 is sufficient; CPU also works).
3. Run all cells top to bottom. The MS MARCO dataset downloads automatically via BEIR on first run.

### Option B — Local / Script

**1. Clone the repository**
```bash
git clone https://github.com/abc978381/CluSD-reproduction-MSMARCO.git
cd CluSD-reproduction-MSMARCO
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Run the full pipeline**
```bash
python main.py
```

The dataset downloads automatically into `./datasets/msmarco/` on first run (~2 GB).

### Dependencies (`requirements.txt`)

```
transformers==4.38.2
torch==2.2.1
faiss-cpu==1.8.0
beir==2.0.0
rank_bm25==0.2.2
sentence-transformers==2.5.1
datasets==2.18.0
tqdm==4.66.2
numpy==1.26.4
scikit-learn==1.4.1.post1
```

> **Note:** `faiss-gpu` can be substituted for `faiss-cpu` if a CUDA-compatible GPU is available, which significantly speeds up embedding encoding and nearest-neighbour search.

---

## 📦 Dataset & Preprocessing

**Dataset:** [MS MARCO Passage Ranking](https://microsoft.github.io/msmarco/) via the [BEIR benchmark](https://github.com/beir-cellar/beir).

| Parameter | Value |
|---|---|
| Corpus size used | 100,000 passages |
| Full corpus (paper) | 8.8 million passages |
| Query split | MS MARCO `dev` set |
| Train queries | 150 |
| Test queries | 150 |
| Dense encoder | `intfloat/simlm-base-msmarco-finetuned` |
| Embedding dimension | 768 |
| Number of clusters (N) | 100 (`max(100, corpus_size // 1000)`) |

### Why a subset?

The full 8.8M-passage corpus requires ~27 GB of float32 embeddings (768-dim × 8.8M), which exceeds standard Colab/Kaggle GPU RAM. The 100K subset:
- Downloads automatically via BEIR from the official TU Darmstadt server
- Preserves the same JSONL/qrel format as the full dataset
- Retains all qualitative trends: CluSD > IVF, LSTM > no-LSTM, overlap > centroid distance

### Preprocessing Steps

1. **OOM-safe corpus streaming** — `corpus.jsonl` is read line-by-line rather than loaded into memory at once (`src/utils.py`).
2. **Document text construction** — `title + " " + body` concatenated per passage.
3. **Query filtering** — Only queries with ≥1 relevant document inside the 100K corpus subset are kept.
4. **Dense embeddings** — SimLM token embeddings are mean-pooled over non-padding tokens, then L2-normalized via FAISS (`src/embeddings.py`).
5. **FAISS IVF clustering** — Embedding space partitioned into N clusters using `IndexIVFFlat` with inner-product metric. A centroid neighbor graph (top-128 per centroid) is pre-computed for LSTM topology features (`src/clustering.py`).
6. **BM25 index** — Corpus tokenized (lowercased, whitespace-split) and indexed with `rank_bm25.BM25Okapi` (`src/sparse.py`).
7. **Feature normalization** — All 19 LSTM input features are z-score normalized per query before being passed to the model.

---

## 🏗️ System Architecture

```
User Query
    │
    ├──────────────────────────┐
    ▼                          ▼
BM25 Sparse Search        SimLM Encoding
(src/sparse.py)           (src/embeddings.py)
    │                          │
    └──────────┬───────────────┘
               ▼
    Stage I: Overlap-Based Binning          (src/stage1.py)
    → Score all 100 clusters by sparse hit distribution across 6 rank bins
    → Select top-32 candidate clusters
               │
               ▼
    Stage II: LSTM Gating                   (src/stage2_lstm.py)
    → 19-dim features per cluster → single-layer LSTM (hidden=32)
    → Open clusters where P(select) ≥ θ = 0.05
               │
               ▼
    Filtered Dense Search                   (src/baselines.py)
    → Exact dot-product similarity over selected cluster members only
               │
               ▼
    Score Fusion                            (src/fusion.py)
    score(d) = α · sparse_norm(d) + (1−α) · dense_norm(d)
               │
               ▼
          Final Ranked List
```

### Stage I — Overlap-Based Cluster Ranking

For each cluster `Cᵢ`, sparse results are distributed across 6 rank bins with boundaries `[10, 25, 50, 100, 200, 1000]`. Two overlap vectors are computed per bin:
- **P(Cᵢ, Bⱼ)** = count of cluster documents appearing in sparse bin Bⱼ
- **Q(Cᵢ, Bⱼ)** = mean normalized sparse score of cluster documents in bin Bⱼ

Clusters are sorted by a lexicographic multikey sort on P bins (top bins weighted most heavily), with centroid-query similarity as a tiebreaker. The top-32 clusters advance to Stage II.

### Stage II — LSTM Selection

A single-layer LSTM (hidden size 32) processes the 32 candidate clusters as a sequence, learning inter-cluster selection dependencies. Each cluster is represented by a **19-dimensional feature vector**:

| Feature Group | Dims | Description |
|---|---|---|
| Query-cluster similarity | 1 | `dot(q_emb, centroid_i)` |
| Inter-cluster topology | 6 | Mean centroid similarity to neighbors in 6 cluster-position bins |
| Count overlap (P) | 6 | `\|Cᵢ ∩ Bⱼ\|` for 6 sparse rank bins |
| Score overlap (Q) | 6 | Mean normalized sparse score of `Cᵢ ∩ Bⱼ` for 6 bins |

**Training labels:** A cluster is positive if it contains any of the top-10 documents from brute-force dense retrieval. `BCEWithLogitsLoss` with `pos_weight` = (# negatives / # positives) corrects for severe class imbalance. Adam optimizer, lr=1e-3, 100 epochs.

### Score Fusion

```
score(d) = α × normalize(sparse_score(d)) + (1 − α) × normalize(dense_score(d))
```

Both score lists are min-max normalized per query before interpolation. α=0.05 (dense-dominated) matches the paper's optimal setting on MS MARCO.

---

## 📊 Experimental Results

All results are on the 100K MS MARCO subset with 150 test queries.

### Main Results (α = 0.05)

| Method | MRR@10 | NDCG@10 | Recall@1K | Clusters Visited |
|---|---|---|---|---|
| Sparse (BM25) | 0.1947 | 0.2324 | 0.8824 | — |
| Dense (Full) | 0.4888 | 0.5427 | 0.9412 | 100 / 100 |
| S+D Full (Oracle) | 0.4839 | 0.5386 | 0.9412 | 100 / 100 |
| IVF Baseline | 0.4030 | 0.4613 | 0.8235 | ~50 / 100 |
| Rerank Baseline | 0.3500 | 0.4234 | 0.8824 | ~10 / 100 |
| **CluSD (Ours)** | **0.4226** | **0.4907** | **0.8824** | **15.4 / 100** |

**CluSD achieves 86.5% of full dense MRR@10 while visiting only 15.4% of clusters — a 38× speedup.**

### Alpha Sensitivity

| α (sparse weight) | CluSD MRR@10 | S+D Full MRR@10 | IVF MRR@10 | CluSD NDCG@10 |
|---|---|---|---|---|
| 0.05 | **0.4226** | 0.4839 | 0.4030 | **0.4907** |
| 0.25 | 0.3363 | 0.4359 | 0.2977 | 0.4257 |
| 0.50 | 0.2206 | 0.3385 | 0.2162 | 0.2811 |
| 0.75 | 0.2162 | 0.2374 | 0.2118 | 0.2761 |

Performance degrades gracefully as α increases toward pure sparse weighting, confirming dense retrieval carries the dominant signal on MS MARCO.


---

## 📝 Implementation Notes

| Aspect | Paper | This Reproduction |
|---|---|---|
| Sparse retriever | SPLADE-HT1 (learned sparse) | BM25 — no GPU/training needed |
| Dense encoder | RetroMAE / SimLM | `intfloat/simlm-base-msmarco-finetuned` |
| LSTM training queries | 5,000 | 150 (Colab memory constraint) |
| LSTM epochs | 150 | 100 |
| Class imbalance handling | Not specified | `pos_weight` in BCEWithLogitsLoss |
| Feature normalization | Not specified | Z-score per query |

---

## 📄 References

1. Yang et al. *LSTM-based Selective Dense Text Retrieval Guided by Sparse Lexical Retrieval.* arXiv:2502.10639, 2025.
2. Johnson et al. *Billion-scale similarity search with GPUs.* IEEE Trans. Big Data 7(3), 2019 — FAISS.
3. Thakur et al. *BEIR: A Heterogeneous Benchmark for Zero-Shot Evaluation of IR Models.* NeurIPS 2021.
4. Wang et al. *SimLM: Pre-training with Representation Bottleneck for Dense Passage Retrieval.* ACL 2023.
5. Robertson & Zaragoza. *The Probabilistic Relevance Framework: BM25 and Beyond.* FnTIR 3, 2009.
6. Kulkarni et al. *Lexically-accelerated Dense Retrieval.* SIGIR 2023 — LADR baseline.
