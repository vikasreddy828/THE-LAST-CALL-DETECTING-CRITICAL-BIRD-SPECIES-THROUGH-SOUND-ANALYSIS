# scripts/fix_stratify.py
import csv, os, re, random, shutil
from collections import defaultdict

MIN_VAL_PER_CLASS = 2  # change to 1 or 3 as you prefer
TRAIN_CSV = "data/train.csv"
VAL_CSV = "data/val.csv"
BACKUP_SUFFIX = ".bak"

def load_rows(path):
    rows = []
    with open(path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for r in reader:
            ap = r['audio_path']
            labels = r.get('labels','').strip()
            if labels == "":
                lbls = []
            else:
                if ',' in labels:
                    lbls = [s.strip() for s in labels.split(',')]
                else:
                    lbls = [s.strip() for s in labels.split()]
            rows.append((ap, lbls))
    return rows

def save_rows(path, rows):
    tmp = path + ".tmp"
    with open(tmp, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['audio_path','labels'])
        for ap, lbls in rows:
            writer.writerow([ap, ",".join(lbls)])
    shutil.move(tmp, path)

# normalize to a common prefix so copies (foo_copy1.mp3) group together
def norm_prefix(path):
    b = os.path.basename(path)
    name = re.sub(r'(_copy\d+)|(\.\w+$)', '', b)  # remove _copyN and extension
    name = name.strip().lower()
    return name

def main():
    random.seed(0)
    train_rows = load_rows(TRAIN_CSV)
    val_rows = load_rows(VAL_CSV)

    # build mapping class -> list of rows
    train_by_class = defaultdict(list)
    val_by_class = defaultdict(list)
    for ap, lbls in train_rows:
        for l in lbls:
            train_by_class[l].append((ap,lbls))
    for ap, lbls in val_rows:
        for l in lbls:
            val_by_class[l].append((ap,lbls))

    # set of prefixes present in val (so we don't move a file whose sibling is already in val)
    val_prefixes = set(norm_prefix(ap) for ap, _ in val_rows)

    moved = []  # (ap, labels, class)
    for cls, train_list in list(train_by_class.items()):
        current_val = len(val_by_class.get(cls, []))
        need = max(0, MIN_VAL_PER_CLASS - current_val)
        if need == 0:
            continue

        # candidate train files for this class where prefix not in val_prefixes
        # keep candidates unique by prefix to avoid moving multiple copies of same original
        candidates = []
        seen_prefixes = set()
        for ap, lbls in train_list:
            p = norm_prefix(ap)
            if p in val_prefixes:
                continue
            if p in seen_prefixes:
                continue
            seen_prefixes.add(p)
            candidates.append((ap, lbls, p))

        # if not enough candidates (rare), fall back to any train files of that class (avoid duplicates)
        if len(candidates) < need:
            # pick from train_list avoiding prefixes already chosen
            for ap, lbls in train_list:
                p = norm_prefix(ap)
                if p in val_prefixes:
                    continue
                if any(p == c[2] for c in candidates):
                    continue
                candidates.append((ap, lbls, p))
                if len(candidates) >= need:
                    break

        # if still not enough, accept files even if prefix present in val (last resort)
        if len(candidates) < need:
            for ap, lbls in train_list:
                p = norm_prefix(ap)
                if any(p == c[2] for c in candidates):
                    continue
                candidates.append((ap, lbls, p))
                if len(candidates) >= need:
                    break

        # randomize and pick 'need' candidates
        random.shuffle(candidates)
        pick = candidates[:need]
        for ap, lbls, p in pick:
            moved.append((ap, lbls, cls))
            val_rows.append((ap, lbls))
            val_prefixes.add(p)

    # remove moved files from train_rows (all occurrences)
    moved_set = set(ap for ap,_,_ in moved)
    new_train_rows = [(ap,lbls) for (ap,lbls) in train_rows if ap not in moved_set]

    # backup originals
    shutil.copy2(TRAIN_CSV, TRAIN_CSV + BACKUP_SUFFIX)
    shutil.copy2(VAL_CSV, VAL_CSV + BACKUP_SUFFIX)

    save_rows(TRAIN_CSV, new_train_rows)
    save_rows(VAL_CSV, val_rows)

    # print summary
    print("Moved", len(moved), "files from train -> val")
    if moved:
        print("Examples moved (up to 20):")
        for ap, lbls, cls in moved[:20]:
            print(" ", ap, " -> class:", cls)
    # per-class summary
    from collections import Counter
    train_counts = Counter()
    val_counts = Counter()
    for ap, lbls in new_train_rows:
        for l in lbls:
            train_counts[l] += 1
    for ap, lbls in val_rows:
        for l in lbls:
            val_counts[l] += 1
    print("\nPer-class after fix (train / val):")
    classes = sorted(set(list(train_counts.keys()) + list(val_counts.keys())))
    for c in classes:
        print(f"{c:30s} {train_counts[c]:4d} / {val_counts[c]:4d}")

if __name__ == "__main__":
    main()
