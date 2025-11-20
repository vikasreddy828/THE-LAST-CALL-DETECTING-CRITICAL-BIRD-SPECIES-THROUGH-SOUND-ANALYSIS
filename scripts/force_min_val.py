# scripts/force_min_val.py
import os, csv, shutil, re
from collections import defaultdict
from src.dataset import load_csv_labels

DATA_ROOT = "."  # project root (your CSVs use paths like 'train/...')

def norm_name(p):
    # normalized basename w/o _copyN and extension, lowercased
    b = os.path.basename(p)
    b = re.sub(r'(_copy\d+)|(\.\w+$)', '', b, flags=re.IGNORECASE)
    return b.lower().strip()

def read_csv_rows(path):
    rows = []
    with open(path, newline='', encoding='utf-8') as f:
        r = csv.DictReader(f)
        for row in r:
            # keep original audio_path and labels string
            ap = row.get('audio_path') or row.get('audio') or row.get('path')
            lbls = row.get('labels','').strip()
            rows.append({'audio_path': ap, 'labels': lbls})
    return rows

def write_csv_rows(path, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['audio_path','labels'])
        writer.writeheader()
        for r in rows:
            writer.writerow({'audio_path': r['audio_path'], 'labels': r['labels']})

def main():
    train_csv = os.path.join('data','train.csv')
    val_csv = os.path.join('data','val.csv')
    # backups
    shutil.copy2(train_csv, train_csv + '.bak')
    shutil.copy2(val_csv, val_csv + '.bak')
    print("Backed up CSVs to .bak")

    train_rows = read_csv_rows(train_csv)
    val_rows = read_csv_rows(val_csv)

    # build map class -> rows (rows are dicts with audio_path & labels string)
    train_by_class = defaultdict(list)
    val_by_class = defaultdict(list)
    for r in train_rows:
        labs = [s.strip() for s in r['labels'].split(',') if s.strip()] if r['labels'] else []
        for l in labs:
            train_by_class[l].append(r)
    for r in val_rows:
        labs = [s.strip() for s in r['labels'].split(',') if s.strip()] if r['labels'] else []
        for l in labs:
            val_by_class[l].append(r)

    moved = []
    # compute val normalized prefixes
    val_norms_by_class = {}
    for cls, rows in val_by_class.items():
        val_norms = set(norm_name(r['audio_path']) for r in rows)
        val_norms_by_class[cls] = val_norms

    # for every class with <2 val samples, move one train sample
    for cls, train_list in sorted(train_by_class.items()):
        val_count = len(val_by_class.get(cls, []))
        if val_count >= 2:
            continue
        # find candidates in train
        candidates = train_list[:]
        # prefer candidate not sharing normalized prefix with existing val
        picked = None
        for r in candidates:
            if norm_name(r['audio_path']) not in val_norms_by_class.get(cls, set()):
                picked = r
                break
        if picked is None and candidates:
            # no prefix-safe candidate, pick first
            picked = candidates[0]
        if picked is None:
            print(f"No candidate found for class {cls} (train empty?)")
            continue

        src_rel = picked['audio_path']  # e.g. 'train/Barn_Owl/xxx.mp3'
        src_path = os.path.join(DATA_ROOT, src_rel)
        if not os.path.exists(src_path):
            print("WARNING: file not found, skipping:", src_path)
            continue
        # create val destination dir (keep same class subdir)
        # replace leading 'train/' with 'val/' if present, otherwise put under val/
        if src_rel.startswith('train/'):
            dst_rel = 'val/' + src_rel[len('train/'):]
        else:
            # fallback: move under val/<same basename>
            dst_rel = os.path.join('val', os.path.basename(src_rel))
        dst_path = os.path.join(DATA_ROOT, dst_rel)
        os.makedirs(os.path.dirname(dst_path), exist_ok=True)
        # move file
        shutil.move(src_path, dst_path)

        # remove picked row from train_rows and add to val_rows
        # match by exact audio_path string
        removed = False
        for i,r in enumerate(train_rows):
            if r['audio_path'] == src_rel:
                train_rows.pop(i)
                removed = True
                break
        if not removed:
            # fallback: try alternative slashes
            for i,r in enumerate(train_rows):
                if r['audio_path'].replace('\\','/') == src_rel.replace('\\','/'):
                    train_rows.pop(i)
                    removed = True
                    break

        # append to val_rows with updated audio_path
        val_rows.append({'audio_path': dst_rel, 'labels': picked['labels']})

        moved.append((src_rel, dst_rel, cls))
        # update val_by_class, val_norms_by_class for subsequent choices
        val_by_class[cls].append({'audio_path': dst_rel, 'labels': picked['labels']})
        val_norms_by_class.setdefault(cls,set()).add(norm_name(dst_rel))

    # write back CSVs
    write_csv_rows(train_csv, train_rows)
    write_csv_rows(val_csv, val_rows)

    print(f"Moved {len(moved)} files from train -> val")
    if moved:
        print("Examples moved:")
        for s,d,c in moved[:50]:
            print(" ", s, "->", d, "  class:", c)

if __name__ == "__main__":
    main()
