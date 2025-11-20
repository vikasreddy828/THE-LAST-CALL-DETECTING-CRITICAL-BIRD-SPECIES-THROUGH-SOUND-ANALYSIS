# src/check_overlap.py

import os
from src.dataset import load_csv_labels

def main():
    train_rows = load_csv_labels("data/train.csv")
    val_rows   = load_csv_labels("data/val.csv")

    train_paths = [r[0] for r in train_rows]
    val_paths   = [r[0] for r in val_rows]

    print("Train rows:", len(train_paths))
    print("Val rows  :", len(val_paths))

    # Exact path overlap
    overlap = set(train_paths) & set(val_paths)
    print("\nOverlap (same path):", len(overlap))
    if overlap:
        print("Examples:")
        for p in list(overlap)[:20]:
            print("  ", p)

    # Basename overlap
    train_base = [os.path.basename(p) for p in train_paths]
    val_base   = [os.path.basename(p) for p in val_paths]

    basename_overlap = set(train_base) & set(val_base)
    print("\nBasename overlap (same filename):", len(basename_overlap))
    if basename_overlap:
        print("Examples:")
        for b in list(basename_overlap)[:20]:
            print("  ", b)

if __name__ == "__main__":
    main()
