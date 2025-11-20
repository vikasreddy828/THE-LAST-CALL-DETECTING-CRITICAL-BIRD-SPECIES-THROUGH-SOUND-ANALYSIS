# check_missing.py
import csv
import os

bad = []
for p in ('data/train.csv', 'data/val.csv'):
    with open(p, encoding='utf-8') as f:
        rdr = csv.DictReader(f)
        for r in rdr:
            path = r['audio_path'].replace('/', os.sep)
            if not os.path.exists(path):
                bad.append((p, path))

print("Missing paths in CSV (file, path) — sample 20:")
for i in bad[:20]:
    print(i)
print("Total missing:", len(bad))
