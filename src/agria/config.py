"""Configuration centrale du projet Agria (chemins relatifs + hyperparamètres).

Les valeurs reprennent exactement celles des notebooks 03 et 04.
Tous les chemins sont relatifs à la racine du dépôt.
"""
from pathlib import Path

# ── Chemins ──────────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "dataset" / "wheat"           # GeoTIFF bruts (non versionnés)
NB2_OUTPUT_DIR = ROOT_DIR / "output_notebook2"      # catalogue + métadonnées des patches
META_DIR = NB2_OUTPUT_DIR / "META"
CATALOGUE_PATH = NB2_OUTPUT_DIR / "catalogue_patches.json"
NB3_OUTPUT_DIR = ROOT_DIR / "output_notebook3"      # weak labels + split
LABELS_DIR = NB3_OUTPUT_DIR / "labels"
SPLIT_PATH = ROOT_DIR / "results" / "split_train_val.json"
MODELS_DIR = ROOT_DIR / "models"
FIGURES_DIR = ROOT_DIR / "results" / "figures"

# ── Données ──────────────────────────────────────────────────────────────────
BAND_NAMES_RAW = ["Blue", "Green", "Red", "Red Edge", "NIR", "NDVI"]
BAND_NAMES_9 = BAND_NAMES_RAW + ["NDRE", "NDWI", "GNDVI"]
NB_BANDES = 9
PATCH_SIZE = 64
STRIDE = 32  # recouvrement 50 %
NODATA_SENTINEL = -9999

# Sessions phénologiques (date du nom de fichier → session)
DATE_TO_SESSION = {
    "05-18": 1, "05-17": 1, "05-16": 1,   # S1 — Émergence
    "06-08": 2, "06-09": 2,               # S2 — Tallage
    "06-21": 3, "06-22": 3,               # S3 — Épiaison
    "07-12": 4, "07-11": 4,               # S4 — Grain laiteux
    "07-25": 5, "07-26": 5,               # S5 — Grain pâteux
}

# ── Weak labels (NDWI brut, double seuil avec zone grise) ────────────────────
SEUIL_HAUT_STRESS = 0.08   # NDWI ≥ +0.08 → label 1 (stress : Green > NIR)
SEUIL_BAS_SAIN = -0.05     # NDWI < −0.05 → label 0 (sain : NIR > Green)
LABEL_AMBIGU = -1

# ── Modèle ───────────────────────────────────────────────────────────────────
EMBEDDING_DIM = 128
PROJECTION_DIM = 64

# ── Entraînement ─────────────────────────────────────────────────────────────
SEED = 42
BATCH_SIZE = 128
NB_EPOCHS = 60
LR = 1e-3
WEIGHT_DECAY = 1e-4
TEMPERATURE = 0.5
LAMBDA_CONTRASTIVE = 0.7
LAMBDA_WEAK = 0.3
ETA_MIN = 1e-6  # cosine annealing
GRAD_CLIP = 1.0

# Modèle retenu pour l'analyse des embeddings
RETAINED_CHECKPOINT = "last_model.pth"  # époque 60
