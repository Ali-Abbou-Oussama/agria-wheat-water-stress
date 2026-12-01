"""Recalcule le score de silhouette des embeddings avec une graine fixe (reproductible).

Protocole (identique au notebook 05, mais déterministe) :
  1. tous les patches du catalogue (train + val), étiquettes faibles du NB3 ;
  2. on retire les patches ambigus (label = -1) ;
  3. tirage de N patches avec numpy.random.default_rng(SEED) ;
  4. embeddings h (backbone, dimension 128) du checkpoint choisi ;
  5. silhouette_score(h, labels), distance euclidienne.

Usage (depuis la racine du dépôt) :
    python scripts/compute_silhouette.py --root "C:/chemin/vers/Agria"

--root doit contenir dataset/wheat/, output_notebook2/ (catalogue + META/) et
output_notebook3/labels/. Le résultat est écrit dans results/silhouette_seed<SEED>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from agria.model import load_model  # noqa: E402
from agria.preprocessing import charger_image_9bandes, extraire_patch  # noqa: E402
from agria.utils import set_seed  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="dossier contenant dataset/ et output_notebook2|3/")
    ap.add_argument("--checkpoint", default=str(REPO / "models" / "last_model.pth"))
    ap.add_argument("--n", type=int, default=5000, help="taille de l'échantillon (5000 comme dans le NB5)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch", type=int, default=256)
    args = ap.parse_args()

    from sklearn.metrics import silhouette_score

    set_seed(args.seed)
    root = Path(args.root)
    meta_dir = root / "output_notebook2" / "META"
    labels_dir = root / "output_notebook3" / "labels"
    catalogue = json.loads((root / "output_notebook2" / "catalogue_patches.json").read_text(encoding="utf-8"))

    # ── 1-2. Index des patches non ambigus (ordre du catalogue, comme le NB5) ──
    items = []
    for e in catalogue:
        stem = Path(e["fichier"]).stem
        pos = np.load(meta_dir / e["chemin_pos"])
        lbl = np.load(labels_dir / f"{stem}_labels.npy")
        tif = root / e["chemin_tif"].replace("\\", "/")
        for (row, col), l in zip(pos, lbl):
            if int(l) != -1:
                items.append((str(tif), int(row), int(col), int(l)))
    print(f"Patches non ambigus : {len(items):,}")

    # ── 3. Échantillon déterministe ──
    rng = np.random.default_rng(args.seed)
    idx = np.sort(rng.choice(len(items), size=min(args.n, len(items)), replace=False))
    by_tif = defaultdict(list)
    for i in idx:
        by_tif[items[i][0]].append(i)

    # ── 4. Embeddings (une image chargée à la fois → faible empreinte mémoire) ──
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.checkpoint, device=device)
    embs, labs = {}, {}
    t0 = time.time()
    for k, (tif, ids) in enumerate(sorted(by_tif.items()), 1):
        img = charger_image_9bandes(tif)
        patches = np.stack([extraire_patch(img, items[i][1], items[i][2]) for i in ids])
        with torch.no_grad():
            for s in range(0, len(ids), args.batch):
                x = torch.from_numpy(patches[s:s + args.batch]).to(device)
                h = model.backbone(x).float().cpu().numpy()   # float32, sans AMP
                for j, i in enumerate(ids[s:s + args.batch]):
                    embs[i] = h[j]
                    labs[i] = items[i][3]
        del img, patches
        print(f"  [{k:>2}/{len(by_tif)}] {Path(tif).name:<16} {len(ids):>4} patches  ({time.time() - t0:.0f}s)")

    X = np.stack([embs[i] for i in idx])
    y = np.array([labs[i] for i in idx])

    # ── 5. Silhouette ──
    sil = float(silhouette_score(X, y))
    out = {
        "checkpoint": Path(args.checkpoint).name,
        "seed": args.seed,
        "n_samples": int(len(idx)),
        "n_stress": int((y == 1).sum()),
        "n_sain": int((y == 0).sum()),
        "device": device,
        "silhouette": round(sil, 4),
    }
    dest = REPO / "results" / f"silhouette_seed{args.seed}.json"
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSilhouette ({out['checkpoint']}, seed={args.seed}, n={out['n_samples']}) = {sil:.4f}")
    print(f"→ {dest}")


if __name__ == "__main__":
    main()
