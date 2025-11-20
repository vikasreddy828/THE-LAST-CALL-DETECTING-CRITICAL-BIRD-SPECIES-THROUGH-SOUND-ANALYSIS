# fix_csv_paths.py
import csv
import os
import shutil

CSV_FILES = ['data/train.csv', 'data/val.csv']

def normalize_slashes(p):
    # store CSV paths with forward-slashes (consistent across OSes)
    return p.replace('\\', '/')

for csv_path in CSV_FILES:
    if not os.path.exists(csv_path):
        print(f"Skipping (not found): {csv_path}")
        continue

    bak = csv_path + '.bak'
    shutil.copy2(csv_path, bak)
    print(f"Backed up {csv_path} -> {bak}")

    with open(csv_path, newline='', encoding='utf-8') as f:
        reader = list(csv.DictReader(f))
        if len(reader) == 0:
            print(f"No rows in {csv_path}, skipping.")
            continue
        fieldnames = reader[0].keys()

    changed = 0
    notfound = []

    out_rows = []
    for row in reader:
        raw = row['audio_path']
        # try as-is
        p_as_is = raw.replace('/', os.sep)
        if os.path.exists(p_as_is):
            out_rows.append(row)
            continue

        # try with data/ prefix
        p_pref = os.path.join('data', p_as_is)
        if os.path.exists(p_pref):
            # update to a normalized csv path "data/..." with forward slashes
            row['audio_path'] = normalize_slashes(os.path.join('data', raw))
            changed += 1
            out_rows.append(row)
            continue

        # try removing leading './' or leading 'data/' if mistakenly duplicated
        alt = raw
        if raw.startswith('data/'):
            alt = raw[len('data/'):]
            if os.path.exists(alt.replace('/', os.sep)):
                row['audio_path'] = normalize_slashes(alt)
                changed += 1
                out_rows.append(row)
                continue

        # not found anywhere we checked — keep original and record
        notfound.append((csv_path, raw))
        out_rows.append(row)

    # write CSV back (overwrite)
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in out_rows:
            # ensure forward-slash style in output
            r['audio_path'] = normalize_slashes(r['audio_path'])
            writer.writerow(r)

    print(f"Processed {csv_path}: changed {changed} rows; notfound {len(notfound)}")
    if len(notfound) > 0:
        print("Examples of notfound (file, path):")
        for nf in notfound[:20]:
            print(" ", nf)
