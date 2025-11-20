# scripts/stratify_by_prefix.py
import os, random, csv
from collections import defaultdict
from src.dataset import load_csv_labels

def normalize_name(p):
    b = os.path.basename(p)
    name = os.path.splitext(b)[0]
    for sep in ("_copy", "-copy", "_v", "-v", "_dup", "-dup"):
        if sep in name:
            name = name.split(sep)[0]
    # also strip trailing _\d+ if present (simple heuristic)
    parts = name.rsplit('_', 1)
    if len(parts) == 2 and parts[1].isdigit():
        name = parts[0]
    return name

def main(train_csv="data/train.csv", val_csv="data/val.csv", out_train="data/train.csv", out_val="data/val.csv",
         val_frac=0.2, min_val_per_class=3, seed=42):
    random.seed(seed)

    rows = load_csv_labels(train_csv)  # if your CSV already contains the whole dataset, else load both and merge
    # If your original data is split already (train.csv and val.csv) you can merge them here, 
    # but usually you want to re-split from a single master list. Adjust accordingly.
    # For safety, we'll merge train + val if val exists:
    if os.path.exists(val_csv):
        rows += load_csv_labels(val_csv)

    # group rows by normalized original-name
    groups = defaultdict(list)   # norm_name -> list of (path, labels)
    for p, labels in rows:
        groups[normalize_name(p)].append((p, labels))

    # decide a single label for each group: take the first label of first file (assumes single-label dataset)
    group_label = {}
    for name, items in groups.items():
        # pick the majority or first label
        first_lbls = items[0][1]
        if len(first_lbls) == 0:
            lbl = "__none__"
        else:
            lbl = first_lbls[0]
        group_label[name] = lbl

    # Build lists per class
    classes_groups = defaultdict(list)
    for g, lbl in group_label.items():
        classes_groups[lbl].append(g)

    train_groups = set()
    val_groups = set()

    # For each class, choose groups for val
    for lbl, g_list in classes_groups.items():
        G = list(g_list)
        random.shuffle(G)
        n = len(G)
        desired = max(min_val_per_class, int(round(val_frac * n)))
        desired = min(desired, n-1)  # keep at least one group train if possible
        if desired <= 0:
            # if only 1 group, keep it in train
            chosen = []
        else:
            chosen = G[:desired]
        val_groups.update(chosen)
        train_groups.update(g for g in G if g not in val_groups)

    # If some groups not assigned (edge cases), put them into train
    all_groups = set(groups.keys())
    assigned = train_groups | val_groups
    unassigned = all_groups - assigned
    for g in unassigned:
        train_groups.add(g)

    # Build final row lists
    train_rows = []
    val_rows = []
    for g, items in groups.items():
        if g in val_groups:
            val_rows.extend(items)
        else:
            train_rows.extend(items)

    # Write CSVs (header: audio_path,labels)
    def write_csv(path, rows_list):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['audio_path', 'labels'])
            for p, labels in rows_list:
                writer.writerow([p, ",".join(labels)])

    # Backup old files if present
    for p in (out_train, out_val):
        if os.path.exists(p):
            os.rename(p, p + ".bak")

    write_csv(out_train, train_rows)
    write_csv(out_val, val_rows)

    print("Wrote:", out_train, "rows:", len(train_rows))
    print("Wrote:", out_val, "rows:", len(val_rows))
    # print class distribution
    from collections import Counter
    ct_train = Counter()
    ct_val = Counter()
    for _, lbs in train_rows:
        for l in lbs: ct_train[l] += 1
    for _, lbs in val_rows:
        for l in lbs: ct_val[l] += 1
    print("Per-class: (train / val)")
    classes = sorted(set(list(ct_train.keys()) + list(ct_val.keys())))
    for c in classes:
        print(f"{c:30s} {ct_train.get(c,0):4d} / {ct_val.get(c,0):4d}")

if __name__ == "__main__":
    main()

