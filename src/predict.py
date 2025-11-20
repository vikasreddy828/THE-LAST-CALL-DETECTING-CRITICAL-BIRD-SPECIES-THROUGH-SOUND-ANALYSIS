# src/predict.py
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import librosa

# ensure src package imports work when running as module
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))

from model import AudioProtoPNet
from dataset import load_csv_labels

def build_label_map(train_csv="data/train.csv"):
    rows = load_csv_labels(train_csv)
    labels = set()
    for _path, lbls in rows:
        for l in lbls:
            labels.add(l)
    labels = sorted(list(labels))
    label2id = {l:i for i,l in enumerate(labels)}
    id2label = {i:l for l,i in label2id.items()}
    return label2id, id2label

def load_checkpoint(model, ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    if isinstance(ckpt, dict):
        # common keys: 'model_state_dict' or 'state_dict'
        if 'model_state_dict' in ckpt:
            state = ckpt['model_state_dict']
        elif 'state_dict' in ckpt:
            state = ckpt['state_dict']
        else:
            # maybe whole checkpoint is state dict already
            state = ckpt
    else:
        state = ckpt
    # allow prefixes like 'module.' (from DataParallel)
    new_state = {}
    for k,v in state.items():
        nk = k
        if k.startswith('module.'):
            nk = k[len('module.'):]
        new_state[nk] = v
    model.load_state_dict(new_state, strict=False)
    return model

def audio_to_input(path, sr=32000, duration=10.0, n_mels=64, hop_length=512, win_length=2048, target_width=224):
    y, _sr = librosa.load(path, sr=sr, mono=True, duration=duration)
    target_len = int(sr * duration)
    if y.shape[0] < target_len:
        y = np.pad(y, (0, target_len - y.shape[0]))
    else:
        y = y[:target_len]

    mel = librosa.feature.melspectrogram(y=y,
                                         sr=sr,
                                         n_fft=win_length,
                                         hop_length=hop_length,
                                         n_mels=n_mels)
    log_mel = librosa.power_to_db(mel, ref=np.max)
    # normalize same as dataset
    log_mel = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-9)
    ch0 = log_mel
    ch1 = librosa.feature.delta(log_mel)
    ch2 = librosa.feature.delta(log_mel, order=2)
    img = np.stack([ch0, ch1, ch2], axis=0).astype(np.float32)  # (3, n_mels, time)
    C, H, W = img.shape
    if W < target_width:
        pad = target_width - W
        img = np.pad(img, ((0,0),(0,0),(0,pad)), mode='constant')
    img = img[:, :target_width, :target_width]  # (3, n_mels, target_width)
    # convert to tensor with shape (1, C, H, W)
    tensor = torch.from_numpy(img).unsqueeze(0)
    return tensor

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--audio", required=True, help="Path to audio file to predict")
    p.add_argument("--checkpoint", required=True, help="Path to checkpoint (pth)")
    p.add_argument("--topk", type=int, default=10, help="Show top-K classes")
    p.add_argument("--threshold", type=float, default=0.2, help="Probability threshold for multilabel")
    p.add_argument("--device", default=None, help="cpu or cuda (default auto)")
    p.add_argument("--train-csv", default="data/train.csv", help="CSV used to build label map")
    p.add_argument("--prototypes-per-class", type=int, default=5, help="If model was trained with different value, set same")
    args = p.parse_args()

    audio_path = args.audio
    ckpt = args.checkpoint
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device)

    if not os.path.exists(audio_path):
        print("Audio file not found:", audio_path)
        return
    if not os.path.exists(ckpt):
        print("Checkpoint not found:", ckpt)
        return

    # build label map from train CSV (same ordering as training)
    label2id, id2label = build_label_map(args.train_csv)
    num_classes = len(label2id)
    print("Detected classes:", num_classes)

    # instantiate model
    model = AudioProtoPNet(num_classes=num_classes,
                           prototypes_per_class=args.prototypes_per_class)
    model.to(device)
    model.eval()

    # load checkpoint
    try:
        load_checkpoint(model, ckpt, device)
    except Exception as e:
        print("Error loading checkpoint:", e)
        return

    # preprocess audio
    x = audio_to_input(audio_path)  # shape (1,3,64,224)
    x = x.to(device)

    with torch.no_grad():
        # forward_logits returns (logits, dists, patches, global_emb)
        logits, dists, patches, global_emb = model.forward_logits(x)
        # logits shape: (B, num_classes)
        probs = torch.sigmoid(logits)[0].cpu().numpy()

    # Print top-k
    idxs = np.argsort(-probs)
    print(f"Predictions for {audio_path}:")
    for i in idxs[:args.topk]:
        print(f"  {id2label[i]:<30} prob: {probs[i]:.4f}")

    # Print any above threshold
    print("\nLabels above threshold (threshold=%.2f):" % args.threshold)
    found = False
    for i in range(len(probs)):
        if probs[i] >= args.threshold:
            print(f"  {id2label[i]:<30} prob: {probs[i]:.4f}")
            found = True
    if not found:
        print("  None (no class above threshold)")

if __name__ == "__main__":
    main()
