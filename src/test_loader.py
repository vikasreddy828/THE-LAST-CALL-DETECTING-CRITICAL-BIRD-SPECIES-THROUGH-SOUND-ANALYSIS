from src.dataset import load_csv_labels, AudioDataset
import sys

rows = load_csv_labels("data/train.csv")
print("Total train rows:", len(rows))
print("First 5 rows:", rows[:5])

labels = set()
for _, lbls in rows:
    labels.update(lbls)
label2id = {l: i for i, l in enumerate(sorted(labels))}
print("Num classes detected:", len(label2id))

# build small dataset and print one sample
ds = AudioDataset(rows[:2], label2id, data_root="data", augment=False)
print("len ds:", len(ds))
x, y = ds[0]
print("sample dtype/shape:", type(x), x.shape, "label vector len:", len(y))

sys.exit(0)
