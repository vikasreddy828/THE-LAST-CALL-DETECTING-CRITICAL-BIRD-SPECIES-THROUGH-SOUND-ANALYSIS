# src/check_stats.py
import os
from collections import Counter, defaultdict
from src.dataset import load_csv_labels

def main():
    train = load_csv_labels("data/train.csv")
    val   = load_csv_labels("data/val.csv")

    def class_counts(rows):
        cnt = Counter()
        examples = defaultdict(list)
        for path, labels in rows:
            for l in labels:
                cnt[l] += 1
                if len(examples[l]) < 5:
                    examples[l].append(path)
        return cnt, examples

    cnt_train, ex_train = class_counts(train)
    cnt_val, ex_val = class_counts(val)

    classes = sorted(set(cnt_train.keys()) | set(cnt_val.keys()))
    print(f"{'Class':40s} {'#train':>7s} {'#val':>7s}")
    print("-"*60)
    for c in classes:
        print(f"{c:40s} {cnt_train.get(c,0):7d} {cnt_val.get(c,0):7d}")

    # show examples for classes with very few val samples
    print("\nClasses with <3 val samples (examples):")
    for c in classes:
        if cnt_val.get(c,0) < 3:
            print(f"\n{c}  train:{cnt_train.get(c,0)}  val:{cnt_val.get(c,0)}")
            print("  train ex:", ex_train.get(c,[])[:3])
            print("  val   ex:", ex_val.get(c,[])[:3])

if __name__ == "__main__":
    main()
