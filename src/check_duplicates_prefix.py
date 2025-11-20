# src/check_duplicates_prefix.py
import os
from src.dataset import load_csv_labels
from collections import defaultdict

def normalize_name(p):
    b = os.path.basename(p)
    # remove "_copyX" or "-copyX" style suffixes and file extension
    name = os.path.splitext(b)[0]
    # common patterns: "_copy\d+", "-copy\d+", "_v\d+", etc. Remove trailing tokens after last '_' or '-'
    # Simple heuristic:
    for sep in ("_copy", "-copy", "_v", "-v"):
        if sep in name:
            name = name.split(sep)[0]
    # optionally also strip trailing numeric suffix
    # return cleaned name
    return name

def main():
    train = [r[0] for r in load_csv_labels("data/train.csv")]
    val   = [r[0] for r in load_csv_labels("data/val.csv")]

    train_norm = defaultdict(list)
    val_norm   = defaultdict(list)

    for p in train:
        train_norm[normalize_name(p)].append(p)
    for p in val:
        val_norm[normalize_name(p)].append(p)

    overlap = set(train_norm.keys()) & set(val_norm.keys())
    print("Normalized-name overlap count:", len(overlap))
    if overlap:
        print("Examples (norm_name -> train examples | val examples):")
        for n in list(overlap)[:30]:
            print(n)
            print("  train:", train_norm[n][:3])
            print("  val  :", val_norm[n][:3])
            print()

if __name__ == "__main__":
    main()
