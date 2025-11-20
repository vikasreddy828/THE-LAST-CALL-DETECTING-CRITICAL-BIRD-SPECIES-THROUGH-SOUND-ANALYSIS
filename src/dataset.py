import os, random
import numpy as np
import librosa
import torch
from torch.utils.data import Dataset

# Simple CSV loader (expects header audio_path,labels)
def load_csv_labels(csv_path):
    rows = []
    import csv
    with open(csv_path, newline='') as f:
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

class AudioDataset(Dataset):
    def __init__(self, rows, label2id, data_root='data', sr=32000, duration=10.0,
                 n_mels=64, hop_length=512, win_length=2048, augment=False):
        self.rows = rows
        self.label2id = label2id
        self.data_root = data_root
        self.sr = sr
        self.duration = duration
        self.n_mels = n_mels
        self.hop_length = hop_length
        self.win_length = win_length
        self.augment = augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        path, labels = self.rows[idx]

        # --- robust full_path resolution (handles "data/...", "train/...", "./train/...", absolute paths)
        # normalize separators
        audio_path_norm = path.replace('\\', os.sep).replace('/', os.sep)

        # strip leading "./" or ".\" if present
        if audio_path_norm.startswith('.' + os.sep):
            audio_path_norm = audio_path_norm[2:]

        # If absolute path, use directly
        if os.path.isabs(audio_path_norm):
            full_path = audio_path_norm
        # If the path already starts with the data_root (e.g., "data/train/..."), use as-is
        elif audio_path_norm == self.data_root or audio_path_norm.startswith(self.data_root + os.sep):
            full_path = audio_path_norm
        else:
            # usual case: "train/..." -> join with data_root -> "data/train/..."
            full_path = os.path.join(self.data_root, audio_path_norm)

        # final fallback: if the constructed full_path doesn't exist but the original path (as given in CSV)
        # exists relative to cwd, try that too.
        if not os.path.exists(full_path) and os.path.exists(path):
            full_path = path
        # --- end path resolution

        y, sr = librosa.load(full_path, sr=self.sr, mono=True, duration=self.duration)
        target_len = int(self.sr * self.duration)
        if y.shape[0] < target_len:
            y = np.pad(y, (0, target_len - y.shape[0]))
        else:
            y = y[:target_len]

        if self.augment:
            if random.random() < 0.3:
                shift = int(0.1 * target_len * (random.random()*2 -1))
                y = np.roll(y, shift)
            if random.random() < 0.3:
                y = y + 0.005 * np.random.randn(len(y))

        mel = librosa.feature.melspectrogram(y=y,
                                     sr=self.sr,
                                     n_fft=self.win_length,
                                     hop_length=self.hop_length,
                                     n_mels=self.n_mels)
        log_mel = librosa.power_to_db(mel, ref=np.max)
        log_mel = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-9)
        ch0 = log_mel
        ch1 = librosa.feature.delta(log_mel)
        ch2 = librosa.feature.delta(log_mel, order=2)
        img = np.stack([ch0, ch1, ch2], axis=0).astype(np.float32)

        # resize to square (simple cropping/padding for speed)
        C, H, W = img.shape
        target = 224
        if W < target:
            pad = target - W
            img = np.pad(img, ((0,0),(0,0),(0,pad)), mode='constant')
        img = img[:, :target, :target]
        # labels to multi-hot
        y_vec = np.zeros(len(self.label2id), dtype=np.float32)
        for lab in labels:
            if lab in self.label2id:
                y_vec[self.label2id[lab]] = 1.0
        return torch.tensor(img), torch.tensor(y_vec)
