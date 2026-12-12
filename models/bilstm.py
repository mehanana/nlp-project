# Character-level BiLSTM that classifies a single token as a valid name (0) or a misspelling (1).
# Trains on data/processed/final, keeps the epoch with the best val F1, and writes test predictions,
# runtime and two figures (probability histogram, per-letter importance heatmap).
# Usage: python models/bilstm.py                     (train, then predict and plot)
#        python models/bilstm.py --plots-only <.pt> (skip training, reuse a saved model,
#        e.g. results/models/bilstm_aug.pt or results/models/bilstm_words_only.pt)

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from evaluation.metrics import METRICS_DIR, PRED_DIR, binary_metrics  
from models.data import CharVocab, encode_batch, load_splits 

# Hyperparameters
SEED = 42
EMBED_DIM = 32
HIDDEN_DIM = 64
BATCH_SIZE = 128
EPOCHS = 15
LR = 1e-3
THRESHOLD = 0.5  # prob >= means misspelling
MODEL_PATH = PROJECT_ROOT / "results/models/bilstm.pt"
FIG_DIR = PROJECT_ROOT / "results/figures"


class BiLSTM(nn.Module):
    # Embedding -> one bidirectional LSTM layer -> linear layer giving one score per token
    def __init__(self, vocab_size):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, EMBED_DIM, padding_idx=0)
        self.lstm = nn.LSTM(EMBED_DIM, HIDDEN_DIM, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * HIDDEN_DIM, 1)

    def forward(self, ids, lengths):
        x = self.embed(ids)
        # Packing so the LSTM skips the padding at the end of short tokens
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)
        # h[-2] is the last forward state, h[-1] is the last backward state
        h = torch.cat([h[-2], h[-1]], dim=1)
        # Raw score, sigmoid is applied in the loss and in predict_probs
        return self.out(h).squeeze(1)


def batches(df, vocab, shuffle=False, rng=None):
    # Yields padded char ids, token lengths, and labels for each batch
    tokens = df["token"].to_numpy()
    labels = df["label"].to_numpy()
    order = rng.permutation(len(df)) if shuffle else np.arange(len(df))
    for start in range(0, len(df), BATCH_SIZE):
        idx = order[start:start + BATCH_SIZE]
        ids, lengths = encode_batch(tokens[idx], vocab)
        yield torch.from_numpy(ids), torch.from_numpy(lengths), torch.from_numpy(labels[idx]).float()


@torch.no_grad()
def predict_probs(model, df, vocab, device):
    # Probability that each token is a misspelling
    model.eval()
    probs = []
    for ids, lengths, _ in batches(df, vocab):
        probs.append(torch.sigmoid(model(ids.to(device), lengths)).cpu())
    return torch.cat(probs).numpy()


def train(splits, vocab, device):
    # Train for EPOCHS epochs and return the model from the epoch with the best val F1
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = BiLSTM(len(vocab)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    # sigmoid + binary cross entropy in one step
    loss_fn = nn.BCEWithLogitsLoss() 
    train_df, val_df = splits["train"], splits["val"]
    best_f1 = -1

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        for ids, lengths, labels in batches(train_df, vocab, shuffle=True, rng=rng):
            optimizer.zero_grad()
            loss = loss_fn(model(ids.to(device), lengths), labels.to(device))
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)

        # Check val F1 after each epoch and keep the best model
        val_pred = (predict_probs(model, val_df, vocab, device) >= THRESHOLD).astype(int)
        f1 = binary_metrics(val_df["label"].to_numpy(), val_pred)["f1"]
        print(f"epoch {epoch}: train loss = {total_loss / len(train_df):.4f}, val F1 = {f1:.3f}")
        if f1 > best_f1:
            best_f1 = f1
            MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), MODEL_PATH)

    print(f"Best val F1 = {best_f1:.3f}")
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    return model

def plot_prob_hist(test, probs):
    # Histogram of the misspelling probability for each kind of token
    groups = [
        ("kaggle", "Real names", "tab:red"),
        ("birkbeck", "Word misspellings (Birkbeck)", "tab:gray"),
        ("perturbed", "Name misspellings (perturbed)", "tab:blue"),
    ]
    bins = np.linspace(0, 1, 41)
    fig, ax = plt.subplots(figsize=(7, 4))
    for source, label, color in groups:
        mask = (test["source"] == source).to_numpy()
        ax.hist(probs[mask], bins=bins, histtype="step", linewidth=2, color=color,
                label=f"{label} (n={mask.sum()})")
    ax.axvline(THRESHOLD, color="black", linestyle="--", label=f"Threshold ({THRESHOLD})")
    ax.set_xlabel("Predicted probability of misspelling")
    ax.set_ylabel("Number of tokens")
    ax.set_title("BiLSTM: predicted probabilities by token type")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "bilstm_prob_hist.png", dpi=200)
    plt.close(fig)
    print(f"Saved {FIG_DIR / 'bilstm_prob_hist.png'}")


@torch.no_grad()
def char_importance(model, token, vocab, device):
    # Blank out one letter at a time and see how much the probability changes
    model.eval()
    ids, lengths = encode_batch([token], vocab)
    n = int(lengths[0])
    ids = np.repeat(ids, n + 1, axis=0)  
    for i in range(n):
        ids[i + 1, i] = 0  
    lengths = np.repeat(lengths, n + 1)
    p = torch.sigmoid(model(torch.from_numpy(ids).to(device), torch.from_numpy(lengths))).cpu().numpy()
    # Positive score means the letter pushes the token toward misspelling
    return p[0], p[0] - p[1:]


def pick_examples(test, probs, max_len=10):
    # One example per case, the most confident one that's short enough to read
    df = test.assign(prob=probs)
    df = df[df["token"].str.len() <= max_len]
    cases = [
        ("Word misspelling, caught", (df["source"] == "birkbeck") & (df["prob"] >= THRESHOLD), False),
        ("Name misspelling, caught", (df["source"] == "perturbed") & (df["prob"] >= THRESHOLD), False),
        ("Name misspelling, missed", (df["source"] == "perturbed") & (df["prob"] < THRESHOLD), True),
        ("Real name, wrongly flagged", (df["source"] == "kaggle") & (df["prob"] >= THRESHOLD), False),
    ]
    examples = []
    for desc, mask, lowest_first in cases:
        rows = df[mask].sort_values("prob", ascending=lowest_first)
        if len(rows):
            examples.append((desc, rows.iloc[0]["token"], rows.iloc[0]["base_id"]))
    return examples


def plot_char_heatmap(model, examples, vocab, device):
    # One row per token, each letter colored by how much it matters
    rows = [(desc, token, base, *char_importance(model, token, vocab, device))
            for desc, token, base in examples]
    width = max(len(token) for _, token, _, _, _ in rows)
    grid = np.full((len(rows), width), np.nan)
    for r, (_, token, _, _, scores) in enumerate(rows):
        grid[r, :len(token)] = scores
    lim = np.nanmax(np.abs(grid)) or 1

    fig, ax = plt.subplots(figsize=(4 + 0.6 * width, 1 + 0.8 * len(rows)))
    im = ax.imshow(grid, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for r, (_, token, _, _, _) in enumerate(rows):
        for c, ch in enumerate(token):
            ax.text(c, r, ch, ha="center", va="center", fontsize=14)
    labels = []
    for desc, token, base, prob, _ in rows:
        origin = f" (from {base})" if base != token else ""
        labels.append(f"{desc}{origin}\np = {prob:.2f}")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(labels)
    ax.set_xticks([])
    ax.set_title("BiLSTM: which letters matter (blank one letter at a time)")
    fig.colorbar(im, ax=ax, label="Change in probability\n(red = pushes toward misspelling)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "bilstm_char_heatmap.png", dpi=200)
    plt.close(fig)
    print(f"Saved {FIG_DIR / 'bilstm_char_heatmap.png'}")


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device}")

    splits = load_splits()
    # Vocab only from train so test doesn't leak in
    vocab = CharVocab(splits["train"]["token"])
    if "--plots-only" in sys.argv:
        # Skip training and reuse a saved model: the path after --plots-only, or MODEL_PATH if none is given
        i = sys.argv.index("--plots-only")
        path = Path(sys.argv[i + 1]) if i + 1 < len(sys.argv) else MODEL_PATH
        if not path.exists():
            sys.exit(f"No saved model at {path}. Pass one, e.g. --plots-only results/models/bilstm_aug.pt")
        model = BiLSTM(len(vocab)).to(device)
        model.load_state_dict(torch.load(path, map_location=device))
    else:
        model = train(splits, vocab, device)

    test = splits["test"]
    start = time.perf_counter()
    probs = predict_probs(model, test, vocab, device)
    elapsed = time.perf_counter() - start
    print(f"Test runtime: {elapsed:.2f}s ({elapsed / len(test) * 1000:.3f} ms per token, {device})")

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    out = test[["token", "label"]].copy()
    out["prob"] = probs
    out["pred"] = (probs >= THRESHOLD).astype(int)
    out.to_csv(PRED_DIR / "bilstm.csv", index=False)
    print(f"Saved predictions to {PRED_DIR / 'bilstm.csv'}")

    # Save runtime so all the models can go in one comparison table
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    runtime = pd.DataFrame([{
        "model": "bilstm",
        "device": str(device),
        "n_tokens": len(test),
        "seconds": elapsed,
        "ms_per_token": elapsed / len(test) * 1000,
    }])
    runtime.to_csv(METRICS_DIR / "bilstm_runtime.csv", index=False)
    print(f"Saved runtime to {METRICS_DIR / 'bilstm_runtime.csv'}")
    
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_prob_hist(test, probs)
    plot_char_heatmap(model, pick_examples(test, probs), vocab, device)