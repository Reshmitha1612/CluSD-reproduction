# LSTM-based Selective Dense Text Retrieval (CluSD)

This repository contains the reproduction of the research paper "LSTM-based Selective Dense Text Retrieval Guided by Sparse Lexical Retrieval" (CluSD). This is part of a course project to evaluate and reproduce fast fusion of dense and sparse retrieval.

## Dataset and Preprocessing
We utilize a robust 100,000 document subset of the MS MARCO dataset (streamed safely to avoid OOM errors). The data is split to ensure queries are specifically separated into a Training set (for the LSTM model) and a Dev set (for final evaluation). All text is lowercased and tokenized for BM25, and encoded using `intfloat/simlm-base-msmarco-finetuned` for dense representations.

## Setup Instructions
1. Install dependencies: `pip install -r requirements.txt`
2. Run the full pipeline: `python main.py`

## Baselines Implemented & Alpha Sensitivity
As per project instructions, we compare CluSD against:
* Pure Sparse (BM25)
* Pure Dense (Full exhaustive search)
* S+D Full (Oracle fusion without cluster skipping)
* IVF Baseline (Standard cluster-based retrieval)
* Reranking Baseline (Dense reranking on top sparse results)

The pipeline automatically conducts a sensitivity analysis across multiple interpolation weights ($\alpha \in [0.05, 0.25, 0.50, 0.75]$) to demonstrate the relationship between the strength of the sparse guide and the resulting hybrid performance.

