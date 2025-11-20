import os, argparse, yaml, math, torch
from torch.utils.data import DataLoader
from dataset import load_csv_labels, AudioDataset
from model import AudioProtoPNet
from utils import compute_metrics
from tqdm import tqdm

def project_prototypes(model, loader, device='cuda'):
    model.eval()
    proto_class = (model.proto2class.argmax(dim=1)).cpu().numpy()
    class_candidates = {c: [] for c in range(model.num_classes)}
    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc='Collect embeddings'):
            imgs = imgs.to(device)
            labels = labels.to(device)
            # use model.forward_logits for convenience
            logits, dists, patches, global_emb = model.forward_logits(imgs)
            if patches is None:
                for b in range(global_emb.size(0)):
                    pos = (labels[b] > 0.5).nonzero(as_tuple=True)[0]
                    for c in pos.cpu().numpy():
                        class_candidates[c].append(global_emb[b].cpu().clone())
            else:
                for b in range(patches.size(0)):
                    pos = (labels[b] > 0.5).nonzero(as_tuple=True)[0]
                    for c in pos.cpu().numpy():
                        class_candidates[c].append(patches[b].reshape(-1, patches.size(-1)).cpu().clone())
    # set prototypes to nearest candidate per prototype
    new_protos = model.prototypes.data.clone().cpu()
    for p_idx in range(model.num_prototypes):
        cls = proto_class[p_idx]
        cand = class_candidates.get(cls, [])
        if len(cand) == 0:
            continue
        stacked = torch.vstack([c.reshape(-1, model.embed_dim) for c in cand])
        proto = model.prototypes.data[p_idx].cpu().unsqueeze(0)
        dists = torch.sum((stacked - proto)**2, dim=1)
        idx = torch.argmin(dists)
        new_protos[p_idx] = stacked[idx]
    model.prototypes.data.copy_(new_protos.to(next(model.parameters()).device))
    model.train()

def train(cfg):
    # --- load rows and labels ---
    data_root = cfg['data']['root']
    train_rows = load_csv_labels(cfg['data']['train_csv'])
    val_rows = load_csv_labels(cfg['data']['val_csv'])
    all_labels = set()
    for _, lbls in train_rows + val_rows:
        all_labels.update(lbls)
    label2id = {l:i for i,l in enumerate(sorted(all_labels))}
    NUM_CLASSES = len(label2id)

    # --- robustly parse training hyperparams from config ---
    # allow strings or numeric values in YAML by casting to correct types
    training_cfg = cfg.get('training', {})
    batch_size = int(training_cfg.get('batch_size', 32))
    epochs = int(training_cfg.get('epochs', 10))
    lr = float(training_cfg.get('lr', 1e-4))
    weight_decay = float(training_cfg.get('weight_decay', 0.0))
    proj_every = int(training_cfg.get('proj_every', 5))

    # --- build datasets / loaders ---
    train_ds = AudioDataset(train_rows, label2id, data_root=data_root, augment=True)
    val_ds = AudioDataset(val_rows, label2id, data_root=data_root, augment=False)
    train_loader =DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=False)
    # --- model & optimizer ---
    model = AudioProtoPNet(NUM_CLASSES, prototypes_per_class=int(cfg['model']['proto_per_class']), embed_dim=int(cfg['model']['embed_dim']))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_map = -1.0
    for epoch in range(1, epochs+1):
        model.train()
        total_loss = 0.0
        if len(train_loader) == 0:
            print("Warning: train_loader is empty. Check data/train.csv and data files.")
        for imgs, labels in tqdm(train_loader, desc=f"Train {epoch}"):
            imgs = imgs.to(device)
            labels = labels.to(device)
            opt.zero_grad()
            logits, dists, patches, global_emb = model.forward_logits(imgs)
            bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
            # simple training without cluster/separation (keeps example short)
            loss = bce
            loss.backward()
            opt.step()
            total_loss += loss.item()
        avg_loss = total_loss / max(1, len(train_loader))
        print(f"Epoch {epoch} loss: {avg_loss:.4f}")

        if epoch % proj_every == 0:
            print('Projecting prototypes...')
            project_prototypes(model, train_loader, device=device)

        # evaluate
        model.eval()
        import numpy as np
        y_true, y_score = [], []
        with torch.no_grad():
            if len(val_loader) == 0:
                print("Warning: val_loader is empty. Check data/val.csv and data files.")
            for imgs, labels in tqdm(val_loader, desc='Eval'):
                imgs = imgs.to(device)
                labels_np = labels.numpy()
                logits, *_ = model.forward_logits(imgs)
                probs = torch.sigmoid(logits).cpu().numpy()
                y_true.append(labels_np)
                y_score.append(probs)
        if len(y_true) == 0:
            print("No validation samples found; skipping metric computation.")
            auroc, mapv = float('nan'), float('nan')
        else:
            y_true = np.vstack(y_true); y_score = np.vstack(y_score)
            auroc, mapv = compute_metrics(y_true, y_score)
        print(f"Val AUROC: {auroc:.4f}, mAP: {mapv:.4f}")
        if not math.isnan(mapv) and mapv > best_map:
            best_map = mapv
            os.makedirs(cfg['logging']['out_dir'], exist_ok=True)
            torch.save({'model_state_dict': model.state_dict(), 'label2id': label2id}, os.path.join(cfg['logging']['out_dir'], 'best.pth'))
            print('Saved best checkpoint.')

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    args = p.parse_args()
    cfg = yaml.safe_load(open(args.config))
    train(cfg)
