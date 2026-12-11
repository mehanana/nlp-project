# Shared helpers for the models: load the train/val/test splits and turn tokens into
# padded character-id arrays for the BiLSTM.

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data/processed/final"
PAD, UNK = 0, 1  # reserved character ids


def load_splits(data_dir=DATA_DIR):
    # label 0 = valid name, label 1 = misspelling
    return {split: pd.read_csv(Path(data_dir) / f"{split}.csv", keep_default_na=False, na_values=[""])
            for split in ["train", "val", "test"]}


class CharVocab:
    def __init__(self, tokens):
        # Index 0 is padding, 1 is for characters not seen in training
        chars = sorted(set("".join(tokens)))
        self.char_to_id = {c: i + 2 for i, c in enumerate(chars)}

    def __len__(self):
        # Number of distinct ids, including PAD and UNK
        return len(self.char_to_id) + 2

    def encode(self, token):
        # Token -> list of character ids
        return [self.char_to_id.get(c, UNK) for c in token.lower()]


def encode_batch(tokens, vocab):
    # Returns padded character ids (batch x longest token) and each token's true length
    encoded = [vocab.encode(t) for t in tokens]
    lengths = np.array([len(e) for e in encoded])
    ids = np.full((len(encoded), lengths.max()), PAD, dtype=np.int64)
    for i, e in enumerate(encoded):
        ids[i, :len(e)] = e
    return ids, lengths


if __name__ == "__main__":
    # Quick check: print split sizes and encode a few example tokens
    splits = load_splits()
    for split, df in splits.items():
        print(f"{split}: {len(df)} rows")
        print(df["source"].value_counts().to_string())

    vocab = CharVocab(splits["train"]["token"])
    print(f"\nVocab size: {len(vocab)} (including PAD and UNK)")

    sample = splits["train"]["token"].head(3).tolist()
    ids, lengths = encode_batch(sample, vocab)
    print(f"\nExample tokens: {sample}")
    print(f"Lengths: {lengths}")
    print(ids)
