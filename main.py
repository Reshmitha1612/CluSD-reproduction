import torch
import numpy as np
from tqdm import tqdm

from src.utils import set_seeds, load_and_split_dataset
from src.sparse import SparseRetriever
from src.embeddings import DenseEncoder
from src.clustering import ClusterManager
from src.stage1 import stage1_select
from src.stage2_lstm import ClusterLSTM, build_features, get_positive_clusters, train_lstm
from src.baselines import dense_only_retrieve, ivf_retrieve, rerank_retrieve
from src.fusion import fuse_results
from src.evaluation import mrr_at_k, ndcg_at_k, recall_at_k

DATASET_NAME = "msmarco"
DATA_SPLIT_NAME = "dev"
N_DOCS_LIMIT = 100000
TOP_K_SPARSE = 1000
N_STAGE1 = 32
LSTM_EPOCHS = 100
LSTM_THRESHOLD = 0.05
ALPHA_VALUES = [0.05, 0.25, 0.50, 0.75]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def main():
    set_seeds()
    print(f"Running on {DEVICE}")

    # 1. Load Data
    doc_ids, doc_texts, queries_all, train_q_ids, test_q_ids, qrels = load_and_split_dataset(
        dataset_name=DATASET_NAME, split_name=DATA_SPLIT_NAME, n_docs=N_DOCS_LIMIT
    )

    # 2. Build Retrievers
    sparse_retriever = SparseRetriever(doc_texts)
    dense_encoder = DenseEncoder(device=DEVICE)
    doc_embeddings = dense_encoder.encode(doc_texts)

    # 3. Dynamic Clustering
    n_dynamic_clusters = max(100, len(doc_texts) // 1000)
    cluster_manager = ClusterManager(doc_embeddings, n_clusters=n_dynamic_clusters)

    # 4. Train LSTM
    print("Preparing LSTM Training Data...")
    train_queries = [queries_all[q] for q in train_q_ids]
    train_q_embs = dense_encoder.encode(train_queries, show_progress=False)
    
    X_train, y_train = [], []
    for i in range(len(train_queries)):
        q_emb = train_q_embs[i]
        sp_res = sparse_retriever.retrieve(train_queries[i], top_k=TOP_K_SPARSE)
        s1 = stage1_select(q_emb, sp_res, cluster_manager, n_select=N_STAGE1)
        feats = build_features(q_emb, s1, cluster_manager)
        pos_c = get_positive_clusters(q_emb, cluster_manager, doc_embeddings)
        
        X_train.append(feats)
        y_train.append([1.0 if cx[0] in pos_c else 0.0 for cx in s1])

    print("Training LSTM Model...")
    lstm_model = ClusterLSTM().to(DEVICE)
    lstm_model = train_lstm(lstm_model, X_train, y_train, epochs=LSTM_EPOCHS, device=DEVICE)

    # 5. Evaluate and Cache Retrievals
    print("\nEvaluating Models on Test Set...")
    test_queries = [queries_all[q] for q in test_q_ids]
    test_q_embs = dense_encoder.encode(test_queries, show_progress=False)
    
    test_cache = []
    lstm_model.eval()
    
    for i, q_id in tqdm(enumerate(test_q_ids), total=len(test_q_ids), desc="Pre-computing Retrievals"):
        q_text, q_emb = test_queries[i], test_q_embs[i]
        relevant = set(qrels.get(q_id, {}).keys())
        if not relevant: continue
            
        sp_res = sparse_retriever.retrieve(q_text, top_k=TOP_K_SPARSE)
        dn_res = dense_only_retrieve(q_emb, doc_embeddings, top_k=TOP_K_SPARSE) # Fixed Top-K
        ivf_res = ivf_retrieve(q_emb, cluster_manager, doc_embeddings)
        rerank_res = rerank_retrieve(q_emb, sp_res, doc_embeddings, top_sparse=TOP_K_SPARSE) # Fixed Top-K
        
        # CluSD logic
        s1 = stage1_select(q_emb, sp_res, cluster_manager, n_select=N_STAGE1)
        feats = build_features(q_emb, s1, cluster_manager)
        with torch.no_grad():
            feat_t = torch.tensor(feats, dtype=torch.float32).unsqueeze(0).to(DEVICE)
            probs = torch.sigmoid(lstm_model(feat_t)).squeeze(0).cpu().numpy()
            
        selected_c = [s1[idx][0] for idx, p in enumerate(probs) if p >= LSTM_THRESHOLD]
        if not selected_c: selected_c = [s1[0][0]] # Fallback
        
        clusd_dense = [(d, float(np.dot(q_emb, doc_embeddings[d]))) for c in selected_c for d in cluster_manager.cluster_to_docs[c]]
        
        test_cache.append({
            "relevant": relevant,
            "sp_res": sp_res, "dn_res": dn_res,
            "ivf_res": ivf_res, "rerank_res": rerank_res, "clusd_dense": clusd_dense,
            "clusters_visited": len(selected_c)
        })

    # 6. Sensitivity Analysis Printing Loop
    all_results = {}
    for alpha_val in ALPHA_VALUES:
        results = {m: {"mrr": [], "ndcg": [], "rec": []} for m in ["Sparse", "Dense", "S+D Full", "IVF Base", "Rerank Base", "CluSD"]}
        results["CluSD"]["clusters"] = []
        
        for cache in test_cache:
            relevant = cache["relevant"]
            sp_res = cache["sp_res"]
            
            eval_docs = {
                "Sparse": [r[0] for r in sp_res],
                "Dense": [r[0] for r in cache["dn_res"]],
                "S+D Full": [r[0] for r in fuse_results(sp_res, cache["dn_res"], alpha_val)],
                "IVF Base": [r[0] for r in fuse_results(sp_res, cache["ivf_res"], alpha_val)],
                "Rerank Base": [r[0] for r in fuse_results(sp_res, cache["rerank_res"], alpha_val)],
                "CluSD": [r[0] for r in fuse_results(sp_res, cache["clusd_dense"], alpha_val)]
            }
            
            results["CluSD"]["clusters"].append(cache["clusters_visited"])

            for name, docs in eval_docs.items():
                results[name]["mrr"].append(mrr_at_k(docs, relevant, doc_ids))
                results[name]["ndcg"].append(ndcg_at_k(docs, relevant, doc_ids))
                results[name]["rec"].append(recall_at_k(docs, relevant, doc_ids, k=1000))
                
        all_results[alpha_val] = results

    for alpha_val, results in all_results.items():
        print(f"\n===========================================================================")
        print(f"RESULTS FOR ALPHA = {alpha_val:<4} (Sparse Weight: {alpha_val*100:.0f}%, Dense Weight: {(1-alpha_val)*100:.0f}%)")
        print(f"===========================================================================")
        print(f"{'Method':<14} | {'MRR@10':<8} | {'NDCG@10':<8} | {'Recall@1K':<9} | {'Clusters'}")
        print("-" * 75)
        for method, m in results.items():
            cls_str = f"{np.mean(m['clusters']):.1f}/{n_dynamic_clusters}" if "clusters" in m else "---"
            print(f"{method:<14} | {np.mean(m['mrr']):.4f}   | {np.mean(m['ndcg']):.4f}   | {np.mean(m['rec']):.4f}    | {cls_str}")
    print("===========================================================================\n")

if __name__ == "__main__":
    main()