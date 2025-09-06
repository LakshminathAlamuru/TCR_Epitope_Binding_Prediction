import os
import h5py
import torch
import numpy as np
import pandas as pd
import torch.nn as nn
from tqdm import tqdm
from argparse import Namespace
from sklearn.metrics import classification_report, roc_auc_score
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from transformers import BertTokenizer, BertModel

########################################
# Configuration
########################################

BASE_DIR = "/Volumes/Laksh_265GB/TCR_Project_Lakshminath_367982169/BindingAffinityPrediction"
CSV_FILE = 'TCREpitopePairs.csv'
full_csv_path = os.path.join(BASE_DIR, CSV_FILE)

EPOCHS = 10
BATCH_SZ = 32
LRATE = 1e-4
RUNS_COUNT = 10
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", DEVICE)

# Load tokenizer/model once
tcr_tokenizer = BertTokenizer.from_pretrained("wukevin/tcr-bert")
tcr_model = BertModel.from_pretrained("wukevin/tcr-bert").to(DEVICE)

########################################
# Data Loading
########################################
df_data = pd.read_csv(full_csv_path)
df_data["binding"] = df_data["binding"].astype(int)

########################################
# Splitting Helpers
########################################
def do_random_split(df):
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    return train_df, test_df, "random"

def do_tcr_split(df):
    tcr_list = df["tcr"].unique()
    train_tcr, test_tcr = train_test_split(tcr_list, test_size=0.2, random_state=42)
    return df[df.tcr.isin(train_tcr)], df[df.tcr.isin(test_tcr)], "tcr"

def do_epi_split(df):
    epi_list = df["epi"].unique()
    train_epi, test_epi = train_test_split(epi_list, test_size=0.2, random_state=42)
    return df[df.epi.isin(train_epi)], df[df.epi.isin(test_epi)], "epi"

########################################
# Embedding Function
########################################
def get_embeddings(seq_list, fname, batch_size=16):
    fpath = os.path.join(BASE_DIR, fname)
    if os.path.exists(fpath):
        print(f"Loaded embeddings from {fpath}")
        return np.load(fpath)

    vecs = []
    max_len = 50
    for start in tqdm(range(0, len(seq_list), batch_size)):
        batch = seq_list[start:start + batch_size]
        spaced = [' '.join(s) for s in batch]
        tokens = tcr_tokenizer(
            spaced,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_len
        ).to(DEVICE)
        with torch.no_grad():
            outs = tcr_model(**tokens)
            # CLS token output
            cls_vec = outs.last_hidden_state[:, 0, :].cpu().numpy()
            vecs.append(cls_vec)

        del tokens, outs, cls_vec
        torch.cuda.empty_cache()

    vecs = np.vstack(vecs)
    np.save(fpath, vecs)
    print(f"Saved embeddings to {fpath}")
    return vecs

########################################
# Dataset Wrapper
########################################
class BindingData(Dataset):
    def __init__(self, feats, labels):
        self.X = torch.tensor(feats, dtype=torch.float32)
        self.y = torch.tensor(labels, dtype=torch.long)
    def __len__(self):
        return len(self.y)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

########################################
# Model Definition
########################################
class FCClassifier(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(in_dim, 1024), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(1024, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, out_dim)
        )
    def forward(self, x):
        return self.layers(x)

########################################
# Metrics
########################################
def evaluate_metrics(labels, probs):
    labels = np.array(labels).flatten()
    probs = np.array(probs).flatten()
    preds = (probs > 0.5).astype(int)

    report = classification_report(
        labels, preds,
        digits=4, output_dict=True,
        labels=[0, 1], zero_division=0
    )

    prec = report['1']['precision'] if '1' in report else 0.0
    rec = report['1']['recall'] if '1' in report else 0.0
    f1 = report['1']['f1-score'] if '1' in report else 0.0
    acc = (preds == labels).mean()
    auc = roc_auc_score(labels, probs) if len(np.unique(labels)) == 2 else 0.0

    return acc, prec, rec, f1, auc

########################################
# Single Experiment
########################################
def single_run(df, split_type):
    if split_type == "tcr":
        train_df, test_df, mode = do_tcr_split(df)
    elif split_type == "epi":
        train_df, test_df, mode = do_epi_split(df)
    elif split_type == "random":
        train_df, test_df, mode = do_random_split(df)
    else:
        raise ValueError("Unsupported split method.")

    # Convert to lists
    train_tcr_list, train_epi_list = train_df["tcr"].tolist(), train_df["epi"].tolist()
    test_tcr_list, test_epi_list = test_df["tcr"].tolist(), test_df["epi"].tolist()

    y_train, y_test = train_df["binding"].values, test_df["binding"].values

    print(f"Processing TCR embeddings for {mode} training data...")
    tcr_train_emb = get_embeddings(train_tcr_list, f'base_tcr_embeddings_train_{mode}.npy')
    print(f"Processing epitope embeddings for {mode} training data...")
    epi_train_emb = get_embeddings(train_epi_list, f'base_epi_embeddings_train_{mode}.npy')

    print(f"Processing TCR embeddings for {mode} test data...")
    tcr_test_emb = get_embeddings(test_tcr_list, f'base_tcr_embeddings_test_{mode}.npy')
    print(f"Processing epitope embeddings for {mode} test data...")
    epi_test_emb = get_embeddings(test_epi_list, f'base_epi_embeddings_test_{mode}.npy')

    X_train = np.concatenate([tcr_train_emb, epi_train_emb], axis=1)
    X_test = np.concatenate([tcr_test_emb, epi_test_emb], axis=1)

    train_ds = BindingData(X_train, y_train)
    test_ds = BindingData(X_test, y_test)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SZ, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SZ)

    model_nn = FCClassifier(X_train.shape[1], 2).to(DEVICE)
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model_nn.parameters(), lr=LRATE)

    best_acc = 0.0
    save_path = f'base_best_model_{mode}.pt'

    for ep in range(1, EPOCHS + 1):
        model_nn.train()
        total_loss = 0
        for bx, by in tqdm(train_loader, desc=f"Epoch {ep}/{EPOCHS} ({mode})"):
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            opt.zero_grad()
            out = model_nn(bx)
            loss = loss_fn(out, by)
            loss.backward()
            opt.step()
            total_loss += loss.item() * bx.size(0)
        print(f"Epoch [{ep}/{EPOCHS}], Loss: {total_loss / len(train_ds):.4f}")

        model_nn.eval()
        all_p, all_l = [], []
        with torch.no_grad():
            for bx, by in test_loader:
                bx, by = bx.to(DEVICE), by.to(DEVICE)
                logits = model_nn(bx)
                p = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
                all_p.extend(p)
                all_l.extend(by.cpu().numpy().flatten())

        acc, prec, rec, f1, auc = evaluate_metrics(all_l, all_p)
        print(f"Val Metrics -> Accuracy: {acc:.4f}, Precision: {prec:.4f}, Recall: {rec:.4f}, F1: {f1:.4f}, AUC: {auc:.4f}")
        if acc > best_acc:
            best_acc = acc
            torch.save(model_nn.state_dict(), save_path)
            print("Saved Best Model")

    # Load best model and final evaluation
    model_nn.load_state_dict(torch.load(save_path))
    model_nn.eval()
    final_probs, final_labels = [], []
    with torch.no_grad():
        for bx, by in test_loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            logits = model_nn(bx)
            p = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            final_probs.extend(p)
            final_labels.extend(by.cpu().numpy().flatten())

    acc, prec, rec, f1, auc = evaluate_metrics(final_labels, final_probs)
    return prec, rec, f1, acc, auc

########################################
# Multi-run wrapper
########################################
def multi_run(df, split, runs=10):
    precs, recs, f1s, accs, aucs = [], [], [], [], []
    for r in range(runs):
        print(f"Run {r+1}/{runs} for split={split}")
        p, rc, f1, acc, auc = single_run(df, split)
        precs.append(p)
        recs.append(rc)
        f1s.append(f1)
        accs.append(acc)
        aucs.append(auc)

    return {
        "Split": split,
        "Precision": np.mean(precs),
        "Recall": np.mean(recs),
        "F1-Score": np.mean(f1s),
        "Accuracy": np.mean(accs),
        "AUC": np.mean(aucs)
    }

splits_to_run = ["tcr", "epi", "random"]
final_results = []

for s in splits_to_run:
    final_results.append(multi_run(df_data, s, runs=10))

results_df = pd.DataFrame(final_results)
print("\nFinal Results Table Over 10 Runs (TCR and EPI Splits):")
print(results_df)
