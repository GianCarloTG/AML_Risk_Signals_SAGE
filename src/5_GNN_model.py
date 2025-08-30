### 0 - Libraries ###
import pandas as pd
import torch
from torch_geometric.data import Data
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, accuracy_score
import numpy as np
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
import time

### 1 - Load Data ###
dataset = 'LI-Medium'
print(dataset)
df = pd.read_parquet(f'/vast.mnt/home/20242222/thesis_spark/data/4_graph/mergedv2_{dataset}.parquet')
df['Timestamp'] = pd.to_datetime(df['Timestamp'])

### Encoding accounts ###
account_encoder = LabelEncoder()
all_accounts = pd.concat([df['FromAccount'], df['ToAccount']]).unique()
account_encoder.fit(all_accounts)
df['FromAccount_enc'] = account_encoder.transform(df['FromAccount'])
df['ToAccount_enc'] = account_encoder.transform(df['ToAccount'])

### Normalize edge features ###
edge_feature_cols = ['Average_amount_daily_WOE_OB', 'Average_num_ops_daily_WOE_OB',
       'Max_amount_daily_WOE_OB', 'STD_amount_WOE_OB', 'Total_amount_WOE_OB',
       'Total_amount_daily_WOE_OB', 'cash_ratio_uns_WOE_OB',
       'least_freq_type_WOE_OB', 'most_freq_type_WOE_OB',
       'AmountReceived_USD_WOE_OB', 'PaymentFormat_WOE_OB']
scaler = StandardScaler()
edge_features = scaler.fit_transform(df[edge_feature_cols])
edge_attr = torch.tensor(edge_features, dtype=torch.float)

### Edge index and labels ###
edge_index = torch.tensor(df[["FromAccount_enc", "ToAccount_enc"]].values.T, dtype=torch.long)
edge_label = torch.tensor(df["IsLaundering"].values, dtype=torch.long)
num_nodes = df[["FromAccount_enc", "ToAccount_enc"]].values.max() + 1

### 2 - Graph Object ###
data = Data(edge_index=edge_index, edge_attr=edge_attr)
data.num_nodes = num_nodes
data.edge_label = edge_label
data.edge_label_index = edge_index

### 2.1 - Graph subsets ###
### This step is due computational problems and imbalancing ###
### The technique used is Downsampling ###
fraud_idx = np.where(data.edge_label.cpu().numpy() == 1)[0]
nonfraud_idx = np.where(data.edge_label.cpu().numpy() == 0)[0]
nonfraud_sample = np.random.choice(nonfraud_idx, size=10 * len(fraud_idx), replace=False)
balanced_idx = np.concatenate([fraud_idx, nonfraud_sample])

### 2.2 - Chronological Train/Test Split ###
df_balanced = df.iloc[balanced_idx].copy()
df_balanced["balanced_idx"] = balanced_idx
df_balanced_sorted = df_balanced.sort_values("Timestamp")
split_point = int(len(df_balanced_sorted) * 0.6)
train_idx = df_balanced_sorted.iloc[:split_point]["balanced_idx"].values
test_idx = df_balanced_sorted.iloc[split_point:]["balanced_idx"].values

### Masks generating ###
train_mask = torch.zeros(edge_index.shape[1], dtype=torch.bool)
test_mask = torch.zeros(edge_index.shape[1], dtype=torch.bool)
train_mask[train_idx] = True
test_mask[test_idx] = True

### Calculate Imbalance rate ###
fraud_ratio = (data.edge_label == 1).sum() / (data.edge_label == 0).sum()
pos_weight = torch.tensor([1.0 / fraud_ratio], device="cuda" if torch.cuda.is_available() else "cpu")

### 3 - Focal Loss ###
### The purpose is to penalize wrong predictions for the training ###
class FocalLoss(torch.nn.Module):
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.bce = torch.nn.BCEWithLogitsLoss(reduction='none')
        self.reduction = reduction

    def forward(self, inputs, targets):
        bce_loss = self.bce(inputs, targets)
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss

### 4 - GNN MODEL ###
### The task is a Edge Classification ###
### SAGEConv 2 layers ###
class EdgeClassifier(torch.nn.Module):
    def __init__(self, num_nodes, embedding_dim, edge_dim, hidden_dim):
        super().__init__()
        self.node_embeddings = torch.nn.Embedding(num_nodes, embedding_dim)
        self.conv1 = SAGEConv(embedding_dim, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, hidden_dim)
        self.dropout = torch.nn.Dropout(0.3)
        self.edge_mlp = torch.nn.Sequential(
            torch.nn.Linear(2 * hidden_dim + edge_dim, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, 1)
        )

    def forward(self, edge_index, edge_attr, edge_label_index):
        x = self.node_embeddings.weight
        x = self.dropout(F.relu(self.conv1(x, edge_index)))
        x = self.dropout(F.relu(self.conv2(x, edge_index)))
        src, dst = edge_label_index
        edge_input = torch.cat([x[src], x[dst], edge_attr], dim=1)
        return self.edge_mlp(edge_input).squeeze()

### 5 - Set - up ###
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = EdgeClassifier(
    num_nodes=num_nodes,
    embedding_dim=64,
    edge_dim=edge_attr.shape[1],
    hidden_dim=64
).to(device)

data = data.to(device)
train_mask = train_mask.to(device)
test_mask = test_mask.to(device)

### Activate loss function ###
use_focal_loss = True
if use_focal_loss:
    loss_fn = FocalLoss(reduction='mean')
else:
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)

### 6 - Train function ###
def train():
    model.train()
    optimizer.zero_grad()
    out = model(data.edge_index, data.edge_attr, data.edge_label_index)
    logits = out[train_mask]
    labels = data.edge_label[train_mask].float()
    loss = loss_fn(logits, labels)
    loss.backward()
    optimizer.step()
    return loss.item()

### 7 - Train function ###
@torch.no_grad()
def evaluate():
    model.eval()
    out = model(data.edge_index, data.edge_attr, data.edge_label_index)
    preds = (torch.sigmoid(out[test_mask]) > 0.5).long().cpu().numpy()
    labels = data.edge_label[test_mask].cpu().numpy()
    # metrics #
    f1 = f1_score(labels, preds, average="binary", zero_division=0)
    precision = precision_score(labels, preds, zero_division=0)
    recall = recall_score(labels, preds, zero_division=0)
    gini =  2*roc_auc_score(labels, preds) - 1,
    accuracy = accuracy_score(labels, preds)
    return f1, precision, recall, gini, accuracy

### 8 - Training loop ###
training_metrics = []
for epoch in range(1, 62):
    start_time = time.time()
    loss = train()
    f1, prec, rec, gini, accuracy = evaluate()
    duration = time.time() - start_time
    # Save to export as DF #
    training_metrics.append({
        "epoch": epoch,
        "loss": loss,
        "f1_score": f1,
        "precision": prec,
        "recall": rec,
        "gini": gini,
        "accuracy":accuracy,
        "time": duration
    })
print(f"Epoch {epoch:02d} | Loss: {loss:.4f} | F1: {f1:.4f}")


# Save df results #
metrics_df = pd.DataFrame(training_metrics)
metrics_df.to_csv(f'/vast.mnt/home/20242222/thesis_spark/results/GNN_GAT/SAGE_{dataset}.csv', index=False)
