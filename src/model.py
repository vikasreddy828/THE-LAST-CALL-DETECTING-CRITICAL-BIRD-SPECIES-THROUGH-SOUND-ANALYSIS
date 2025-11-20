
import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    import timm
    HAVE_TIMM = True
except:
    HAVE_TIMM = False
from torchvision import models

class AudioProtoPNet(nn.Module):
    def __init__(self, num_classes, prototypes_per_class=5, embed_dim=1024):
        super().__init__()
        self.num_classes = num_classes
        self.prototypes_per_class = prototypes_per_class
        self.num_prototypes = num_classes * prototypes_per_class
        self.embed_dim = embed_dim
        if HAVE_TIMM:
            self.backbone = timm.create_model('convnext_base', pretrained=True, features_only=True, out_indices=[3])
            backbone_out = self.backbone.feature_info.channels()[-1]
        else:
            base = models.convnext_base(pretrained=True)
            base.head = nn.Identity()
            self.backbone = base
            backbone_out = 1024
        self.project = nn.Linear(backbone_out, embed_dim)
        self.prototypes = nn.Parameter(torch.randn(self.num_prototypes, embed_dim) * 1e-2)
        proto2class = torch.zeros(self.num_prototypes, num_classes)
        for c in range(num_classes):
            for p in range(prototypes_per_class):
                proto2class[c*prototypes_per_class + p, c] = 1.0
        self.register_buffer('proto2class', proto2class)
        self.class_bias = nn.Parameter(torch.zeros(num_classes))

    def forward(self, x):
        if HAVE_TIMM and isinstance(self.backbone(x), list):
            feats = self.backbone(x)[-1]
            B, C, Hf, Wf = feats.shape
            patches = feats.permute(0,2,3,1).reshape(B, Hf*Wf, C)
            proj = self.project(patches)
            global_emb = proj.mean(dim=1)
            return proj, global_emb
        else:
            vec = self.backbone(x)
            if vec.dim() == 4:
                vec = vec.flatten(1)
            emb = self.project(vec)
            return None, emb

    def prototype_distances(self, embeddings):
        if embeddings.dim() == 2:
            e = embeddings.unsqueeze(1)
            prot = self.prototypes.unsqueeze(0)
            dists = torch.sum((e - prot)**2, dim=-1)
            return dists
        elif embeddings.dim() == 3:
            B, P, E = embeddings.shape
            e = embeddings.unsqueeze(2)
            p = self.prototypes.unsqueeze(0).unsqueeze(0)
            d = torch.sum((e - p)**2, dim=-1)
            min_dists, _ = d.min(dim=1)
            return min_dists
        else:
            raise ValueError

    def logits_from_dists(self, dists):
        scores = -torch.matmul(dists, self.proto2class) / (self.prototypes_per_class if self.prototypes_per_class>0 else 1.0)
        logits = scores + self.class_bias
        return logits

    def forward_logits(self, x):
        patches, global_emb = self.forward(x)
        if patches is not None:
            dists = self.prototype_distances(patches)
        else:
            dists = self.prototype_distances(global_emb)
        logits = self.logits_from_dists(dists)
        return logits, dists, patches, global_emb
