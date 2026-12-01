"""Dataset PyTorch, augmentations SimCLR multispectrales et sampler (notebooks 03–04)."""
from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset

from .config import PATCH_SIZE
from .preprocessing import charger_image_9bandes, extraire_patch


class AugmentationsSimCLR:
    """Augmentations SimCLR adaptées au multispectral [9, 64, 64].

    Flips, rotations de 90°, bruit gaussien, cutout et jitter spectral par bande.
    Renvoie deux vues indépendantes du même patch.
    """

    def __init__(self, noise_std=0.02, cutout_size=16, jitter_alpha=0.05,
                 p_flip=0.5, p_rot=0.5, p_noise=0.5, p_cut=0.3, p_jit=0.3,
                 patch_size=PATCH_SIZE):
        self.noise_std = noise_std
        self.cutout_size = cutout_size
        self.jitter_alpha = jitter_alpha
        self.p_flip, self.p_rot = p_flip, p_rot
        self.p_noise, self.p_cut, self.p_jit = p_noise, p_cut, p_jit
        self.patch_size = patch_size

    def _aug(self, x: torch.Tensor) -> torch.Tensor:
        x = x.clone()
        if torch.rand(1) < self.p_flip:
            x = TF.hflip(x)
        if torch.rand(1) < self.p_flip:
            x = TF.vflip(x)
        if torch.rand(1) < self.p_rot:
            x = TF.rotate(x, int(torch.randint(1, 4, (1,))) * 90)
        if torch.rand(1) < self.p_noise:
            x = torch.clamp(x + torch.randn_like(x) * self.noise_std, 0.0, 1.0)
        if torch.rand(1) < self.p_cut:
            h0 = int(torch.randint(0, self.patch_size - self.cutout_size, (1,)))
            w0 = int(torch.randint(0, self.patch_size - self.cutout_size, (1,)))
            x[:, h0:h0 + self.cutout_size, w0:w0 + self.cutout_size] = 0.0
        if torch.rand(1) < self.p_jit:
            f = 1.0 + (torch.rand(x.shape[0], 1, 1) - 0.5) * 2 * self.jitter_alpha
            x = torch.clamp(x * f, 0.0, 1.0)
        return x

    def __call__(self, t: torch.Tensor):
        return self._aug(t), self._aug(t)


class ImageCache:
    """Cache mémoire des images 9 bandes (une entrée par GeoTIFF)."""

    def __init__(self):
        self._cache: dict[str, np.ndarray] = {}

    def get(self, chemin_tif: str) -> np.ndarray:
        if chemin_tif not in self._cache:
            self._cache[chemin_tif] = charger_image_9bandes(chemin_tif)
        return self._cache[chemin_tif]

    def precharger(self, catalogue) -> None:
        for chemin in sorted({e["chemin_tif"] for e in catalogue}):
            self.get(chemin)


class WheatStressDataset(Dataset):
    """Patches 64×64 chargés à la volée depuis les GeoTIFF via le catalogue du NB2."""

    def __init__(self, catalogue, meta_dir, labels_dir, augmentations=None,
                 exclure_ambigus=True, cache: ImageCache | None = None,
                 patch_size=PATCH_SIZE):
        self.augmentations = augmentations
        self.cache = cache or ImageCache()
        self.patch_size = patch_size
        self.index = []

        for entry in catalogue:
            nom_base = Path(entry["fichier"]).stem
            pos_path = os.path.join(meta_dir, entry["chemin_pos"])
            ndwi_path = os.path.join(meta_dir, entry["chemin_ndwi"])
            lbl_path = os.path.join(labels_dir, f"{nom_base}_labels.npy")
            if not all(os.path.exists(p) for p in (pos_path, ndwi_path, lbl_path)):
                continue

            positions = np.load(pos_path)
            ndwi_bruts = np.load(ndwi_path)
            labels = np.load(lbl_path)
            for lbl, ndwi_b, (row, col) in zip(labels, ndwi_bruts, positions):
                if exclure_ambigus and int(lbl) == -1:
                    continue
                self.index.append({
                    "chemin_tif": entry["chemin_tif"],
                    "row": int(row), "col": int(col),
                    "label": int(lbl), "ndwi_brut": float(ndwi_b),
                    "plot_id": entry["plot_id"], "session": entry["session_num"],
                })

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        item = self.index[idx]
        img_9b = self.cache.get(item["chemin_tif"])
        patch = torch.from_numpy(
            extraire_patch(img_9b, item["row"], item["col"], self.patch_size)
        ).float()
        if self.augmentations is not None:
            v1, v2 = self.augmentations(patch)
        else:
            v1 = v2 = patch.clone()
        return {
            "view1": v1, "view2": v2, "patch_orig": patch,
            "label": torch.tensor(item["label"], dtype=torch.long),
            "ndwi_brut": torch.tensor(item["ndwi_brut"], dtype=torch.float32),
            "plot_id": item["plot_id"],
            "session": torch.tensor(item["session"], dtype=torch.long),
        }

    def get_labels_array(self) -> np.ndarray:
        return np.array([i["label"] for i in self.index], dtype=np.int64)


class GeoTIFFBatchSampler(torch.utils.data.Sampler):
    """Regroupe les batches par GeoTIFF (localité mémoire) avec rééchantillonnage pondéré des classes."""

    def __init__(self, dataset: WheatStressDataset, batch_size: int, weights: np.ndarray):
        self.batch_size = batch_size
        self.weights = weights
        groups = defaultdict(list)
        for i, item in enumerate(dataset.index):
            groups[item["chemin_tif"]].append(i)
        self.groups = list(groups.values())

    def __iter__(self):
        ordered = []
        for g in torch.randperm(len(self.groups)).tolist():
            idxs = self.groups[g]
            w = torch.tensor(self.weights[idxs], dtype=torch.float32)
            chosen = torch.multinomial(w, len(idxs), replacement=True).tolist()
            ordered.extend(idxs[c] for c in chosen)
        for i in range(0, len(ordered) - self.batch_size + 1, self.batch_size):
            yield ordered[i:i + self.batch_size]

    def __len__(self):
        return sum(len(g) for g in self.groups) // self.batch_size


def class_balanced_weights(labels: np.ndarray) -> np.ndarray:
    """Poids inverses à la fréquence de classe (comme dans le NB4)."""
    counts = np.bincount(labels, minlength=2)
    total = len(labels)
    return np.array([total / (2.0 * max(counts[int(l)], 1)) for l in labels], dtype=np.float32)
