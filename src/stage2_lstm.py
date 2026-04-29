import numpy as np
import torch
import torch.nn as nn

class ClusterLSTM(nn.Module):
    def __init__(self, input_size=19, hidden_size=32):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out).squeeze(-1) 

def build_features(query_emb, stage1_clusters, cluster_manager):
    u_bins, v_bins = 6, 6
    n = len(stage1_clusters)
    bin_size = max(1, n // u_bins)
    c_bins = [stage1_clusters[i*bin_size : (i+1)*bin_size] for i in range(u_bins)]
    
    features = []
    for c_id, P, Q, c_sim in stage1_clusters:
        f_qc = [c_sim]
        f_ic = []
        for b in c_bins:
            if b:
                neighbor_set = set(cluster_manager.cluster_neighbors.get(c_id, []))
                relevant = [cx[0] for cx in b if cx[0] in neighbor_set]
                if relevant:
                    f_ic.append(float(np.mean([cluster_manager.centroid_sims[c_id][ci] for ci in relevant])))
                else:
                    f_ic.append(float(np.mean([np.dot(cluster_manager.centroids[c_id], cluster_manager.centroids[cx[0]]) for cx in b])))
            else:
                f_ic.append(0.0)
                
        features.append(f_qc + f_ic + (P + [0]*v_bins)[:v_bins] + (Q + [0.0]*v_bins)[:v_bins]) 
        
    feat_matrix = np.array(features, dtype=np.float32)
    means = feat_matrix.mean(axis=0, keepdims=True)
    stds = feat_matrix.std(axis=0, keepdims=True) + 1e-9
    return (feat_matrix - means) / stds

def get_positive_clusters(query_emb, cluster_manager, doc_embeddings, top_k=10):
    sims = np.dot(doc_embeddings, query_emb)
    top_docs = np.argsort(sims)[::-1][:top_k]
    return {cluster_manager.doc_cluster_ids[d] for d in top_docs}

def train_lstm(lstm_model, X_train, y_train, epochs=100, lr=1e-3, device="cuda"):
    X_tensor = torch.tensor(np.array(X_train), dtype=torch.float32).to(device)
    y_tensor = torch.tensor(np.array(y_train), dtype=torch.float32).to(device)
    
    pos_weight = torch.tensor([(y_tensor == 0).sum() / max((y_tensor == 1).sum(), 1)]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(lstm_model.parameters(), lr=lr)
    
    lstm_model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        logits = lstm_model(X_tensor)
        loss = criterion(logits, y_tensor)
        loss.backward()
        optimizer.step()
    return lstm_model