import os
import h5py
import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
from argparse import Namespace
from transformers import BertTokenizer, BertModel
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

########################################
# Core Config
########################################
BASE_DIR = "/Volumes/Laksh_265GB/TCR_Project_Lakshminath_367982169/BindingAffinityPrediction"
DATA_FILE = 'TCREpitopePairs.csv'
DATA_PATH = os.path.join(BASE_DIR, DATA_FILE)

EPOCHS = 10
BATCH_SIZE = 16
LR = 1e-4
HEADS = 4
HIDDEN_UNITS = 512
DROPOUT_RATE = 0.25
RUNS = 10

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("Using device:", DEVICE)

TOKENIZER = BertTokenizer.from_pretrained("wukevin/tcr-bert")
BERT_MODEL = BertModel.from_pretrained("wukevin/tcr-bert").to(DEVICE)

########################################
# Load and prepare data
########################################
raw_df = pd.read_csv(DATA_PATH)
raw_df['binding'] = raw_df['binding'].astype(int)

########################################
# Splitting helpers
########################################
def split_random(df):
    tr, te = train_test_split(df, test_size=0.2, random_state=42)
    return tr, te, "random"

def split_by_tcr(df):
    tcrs = df['tcr'].unique()
    tr_ids, te_ids = train_test_split(tcrs, test_size=0.2, random_state=42)
    return df[df['tcr'].isin(tr_ids)], df[df['tcr'].isin(te_ids)], "tcr"

def split_by_epi(df):
    epis = df['epi'].unique()
    tr_ids, te_ids = train_test_split(epis, test_size=0.2, random_state=42)
    return df[df['epi'].isin(tr_ids)], df[df['epi'].isin(te_ids)], "epi"

########################################
# Embedding creation
########################################
def create_embeddings(seq_list, fname, max_len, bsz=16):
    fpath = os.path.join(BASE_DIR, fname)
    dim = 768

    if os.path.exists(fpath):
        print(f"Embeddings file {fpath} already exists. Using existing file.")
        return fpath

    with h5py.File(fpath, 'w') as h5f:
        storage = h5f.create_dataset('embeddings', shape=(len(seq_list), max_len, dim), dtype='float32')
        for start in tqdm(range(0, len(seq_list), bsz), desc=f"Processing {fname}"):
            batch = seq_list[start:start+bsz]
            spaced = [' '.join(s) for s in batch]
            inputs = TOKENIZER(spaced, return_tensors='pt', padding='max_length', truncation=True, max_length=max_len).to(DEVICE)
            with torch.no_grad():
                out = BERT_MODEL(**inputs).last_hidden_state.cpu().numpy()
            storage[start:start+bsz] = out
            del inputs, out
            torch.cuda.empty_cache()
    print(f"Saved embeddings to {fpath}")
    return fpath

########################################
# Dataset object
########################################
class PairDataset(Dataset):
    def __init__(self, tcr_path, epi_path, y_vals):
        self.labels = y_vals
        self.tcr_h5 = h5py.File(tcr_path, 'r')
        self.epi_h5 = h5py.File(epi_path, 'r')
        self.tcr_emb = self.tcr_h5['embeddings']
        self.epi_emb = self.epi_h5['embeddings']

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.tcr_emb[idx], dtype=torch.float32),
            torch.tensor(self.epi_emb[idx], dtype=torch.float32),
            torch.tensor(self.labels[idx], dtype=torch.long)
        )

    def __del__(self):
        self.tcr_h5.close()
        self.epi_h5.close()

########################################
# Model
########################################
class CrossAttentionBiNet(nn.Module):
    def __init__(self, emb_dim, cfg):
        super().__init__()
        self.attn_tcr = nn.MultiheadAttention(embed_dim=emb_dim, num_heads=cfg.heads, batch_first=True)
        self.attn_epi = nn.MultiheadAttention(embed_dim=emb_dim, num_heads=cfg.heads, batch_first=True)
        
        hidden1 = 2 * cfg.lin_size
        hidden2 = cfg.lin_size

        self.fc = nn.Sequential(
            nn.Linear(2 * emb_dim, hidden1),
            nn.BatchNorm1d(hidden1),
            nn.Dropout(cfg.drop_rate),
            nn.SiLU(),
            nn.Linear(hidden1, hidden2),
            nn.BatchNorm1d(hidden2),
            nn.Dropout(cfg.drop_rate),
            nn.SiLU(),
            nn.Linear(hidden2, 1),
            nn.Sigmoid()
        )

    def forward(self, tcr, epi):
        attn_t, _ = self.attn_tcr(tcr, epi, epi)
        attn_e, _ = self.attn_epi(epi, tcr, tcr)
        pooled_t = attn_t.mean(dim=1)
        pooled_e = attn_e.mean(dim=1)
        return self.fc(torch.cat((pooled_t, pooled_e), dim=1))

########################################
# Metrics
########################################
def calc_metrics(labels, probs):
    labels = np.array(labels).flatten()
    probs = np.array(probs).flatten()
    preds = (probs > 0.5).astype(int)

    rep = classification_report(labels, preds, digits=4, output_dict=True, labels=[0,1], zero_division=0)
    prec = rep.get('1', {}).get('precision', 0.0)
    rec = rep.get('1', {}).get('recall', 0.0)
    f1 = rep.get('1', {}).get('f1-score', 0.0)
    acc = (preds == labels).mean()
    auc = roc_auc_score(labels, probs) if len(np.unique(labels)) == 2 else 0.0
    return acc, prec, rec, f1, auc

########################################
# One training run
########################################
def single_run(df, split_mode, max_len):
    if split_mode == "tcr":
        tr_df, te_df, stype = split_by_tcr(df)
    elif split_mode == "epi":
        tr_df, te_df, stype = split_by_epi(df)
    elif split_mode == "random":
        tr_df, te_df, stype = split_random(df)
    else:
        raise ValueError("Unsupported split")

    y_tr, y_te = tr_df['binding'].values, te_df['binding'].values
    tcr_tr_path = create_embeddings(tr_df['tcr'].tolist(), f"tcr_embeddings_train_{stype}_len{max_len}.h5", max_len)
    epi_tr_path = create_embeddings(tr_df['epi'].tolist(), f"epi_embeddings_train_{stype}_len{max_len}.h5", max_len)
    tcr_te_path = create_embeddings(te_df['tcr'].tolist(), f"tcr_embeddings_test_{stype}_len{max_len}.h5", max_len)
    epi_te_path = create_embeddings(te_df['epi'].tolist(), f"epi_embeddings_test_{stype}_len{max_len}.h5", max_len)

    train_ds = PairDataset(tcr_tr_path, epi_tr_path, y_tr)
    test_ds = PairDataset(tcr_te_path, epi_te_path, y_te)

    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_dl = DataLoader(test_ds, batch_size=BATCH_SIZE)

    args = Namespace(heads=HEADS, lin_size=HIDDEN_UNITS, drop_rate=DROPOUT_RATE, max_len_tcr=max_len, max_len_epi=max_len)
    model = CrossAttentionBiNet(768, args).to(DEVICE)
    loss_fn = nn.BCELoss()
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    best_acc = 0.0
    best_path = f"best_model_{stype}_len{max_len}.pt"

    for ep in range(1, EPOCHS+1):
        model.train()
        total_loss = 0
        for tcr_b, epi_b, y_b in tqdm(train_dl, desc=f"Epoch {ep}/{EPOCHS} ({stype}, len={max_len})"):
            tcr_b, epi_b, y_b = tcr_b.to(DEVICE), epi_b.to(DEVICE), y_b.to(DEVICE).float().unsqueeze(1)
            opt.zero_grad()
            preds = model(tcr_b, epi_b)
            loss = loss_fn(preds, y_b)
            loss.backward()
            opt.step()
            total_loss += loss.item() * tcr_b.size(0)
        print(f"Epoch [{ep}/{EPOCHS}], Loss: {total_loss/len(train_ds):.4f}")

        model.eval()
        probs_all, labels_all = [], []
        with torch.no_grad():
            for tcr_b, epi_b, y_b in test_dl:
                tcr_b, epi_b, y_b = tcr_b.to(DEVICE), epi_b.to(DEVICE), y_b.to(DEVICE).float().unsqueeze(1)
                out = model(tcr_b, epi_b)
                probs_all.extend(out.cpu().numpy().flatten())
                labels_all.extend(y_b.cpu().numpy().flatten())

        acc, prec, rec, f1, auc = calc_metrics(labels_all, probs_all)
        print(f"Val Metrics -> Accuracy: {acc:.4f}, Precision: {prec:.4f}, Recall: {rec:.4f}, F1: {f1:.4f}, AUC: {auc:.4f}")
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), best_path)
            print("Saved Best Model")

    model.load_state_dict(torch.load(best_path))
    model.eval()
    probs_all, labels_all = [], []
    with torch.no_grad():
        for tcr_b, epi_b, y_b in test_dl:
            tcr_b, epi_b, y_b = tcr_b.to(DEVICE), epi_b.to(DEVICE), y_b.to(DEVICE).float().unsqueeze(1)
            out = model(tcr_b, epi_b)
            probs_all.extend(out.cpu().numpy().flatten())
            labels_all.extend(y_b.cpu().numpy().flatten())
    acc, prec, rec, f1, auc = calc_metrics(labels_all, probs_all)
    return prec, rec, f1, acc, auc, max_len

########################################
# Run multiple
########################################
def repeat_runs(df, split, max_len, n=10):
    pr_list, rc_list, f1_list, ac_list, auc_list = [], [], [], [], []
    for i in range(n):
        print(f"Run {i+1}/{n} for split={split}, max_length={max_len}")
        pr, rc, f1, ac, auc, _ = single_run(df, split, max_len)
        pr_list.append(pr)
        rc_list.append(rc)
        f1_list.append(f1)
        ac_list.append(ac)
        auc_list.append(auc)
    return {
        'Split': split,
        'Max_Length': max_len,
        'Precision': np.mean(pr_list),
        'Recall': np.mean(rc_list),
        'F1-Score': np.mean(f1_list),
        'Accuracy': np.mean(ac_list),
        'AUC': np.mean(auc_list)
    }

########################################
# Main execution
########################################
SPLITS = ["tcr", "epi", "random"]
MAX_LENS = [3]
all_results = []

for sp in SPLITS:
    for ml in MAX_LENS:
        all_results.append(repeat_runs(raw_df, sp, ml, n=RUNS))

final_df = pd.DataFrame(all_results)
print("\nFinal Results Table Over 10 Runs (TCR and EPI Splits):")
print(final_df)
