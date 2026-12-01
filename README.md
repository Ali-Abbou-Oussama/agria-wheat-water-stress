# 🌾 Agria — Détection du stress hydrique du blé par apprentissage contrastif auto-supervisé

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![SimCLR](https://img.shields.io/badge/Self--supervised-SimCLR-6f42c1)](https://arxiv.org/abs/2002.05709)
[![Données](https://img.shields.io/badge/Données-UAV%20multispectral-2e7d32)](data/README.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> Projet de fin d'études : détecter le **stress hydrique du blé** sur des images **multispectrales de drone**, avec très peu d'annotations, grâce à l'**apprentissage contrastif auto-supervisé (SimCLR)** guidé par des **pseudo-étiquettes spectrales (NDWI)**.

<p align="center">
  <img src="results/figures/evaluation/fig0_SYNTHESE_SOUTENANCE.png" width="92%" alt="Figure de synthèse">
  <br><em>Synthèse : espace latent (t-SNE), matrice de confusion, stress par phase, courbe ROC et métriques.</em>
</p>

| Silhouette (embeddings) | ROC-AUC | F1-score | Paramètres |
|:---:|:---:|:---:|:---:|
| **0,601** ¹ | **0,989** | **0,878** | 268 546 |

<sub>¹ 0,593 dans le mémoire ; voir la note dans <a href="#métriques-quantitatives">Métriques quantitatives</a>.</sub>

---

## Sommaire

- [Contexte et problématique](#contexte-et-problématique)
- [Données](#données)
- [Pipeline](#pipeline)
- [Les 5 notebooks](#les-5-notebooks)
- [Méthode](#méthode)
- [Résultats](#résultats)
- [Limites et perspectives](#limites-et-perspectives)
- [Installation](#installation)
- [Utilisation](#utilisation)
- [Structure du dépôt](#structure-du-dépôt)
- [Auteurs et encadrement](#auteurs-et-encadrement) · [Licence](#licence) · [Contact](#contact)
- [English summary](#english-summary)

---

## Contexte et problématique

Le stress hydrique est l'une des premières causes de perte de rendement du blé. Les drones multispectraux permettent de surveiller les parcelles à haute résolution, mais **annoter des centaines de milliers de patches à la main est irréaliste**.

**Question :** peut-on apprendre des représentations qui séparent les zones saines des zones stressées **sans étiquettes manuelles**, en combinant :

1. l'**apprentissage contrastif** (SimCLR), qui apprend la structure des images par invariance aux augmentations ;
2. une **supervision faible**, avec des pseudo-étiquettes issues de l'indice NDWI ?

Le projet s'inscrit dans le contexte de la plateforme **Agria**, une plateforme d'agriculture de précision par IA et imagerie drone.

<p align="center">
  <img src="docs/img/agria_carte_parcelle.jpg" width="49%" alt="Carte de parcelle sur la plateforme Agria">
  <img src="docs/img/agria_calendrier_cultural.jpg" width="49%" alt="Calendrier cultural sur la plateforme Agria">
  <br><em>Plateforme Agria : carte des zones d'une parcelle (gauche) et suivi temporel des missions drone (droite).</em>
</p>

## Données

**A Multispectral UAV Imagery Dataset of Wheat, Soybean and Barley Crops in East Kazakhstan** — Maulit et al., *Data* 8(5):88, 2023 ([DOI](https://doi.org/10.3390/data8050088), [Zenodo](https://zenodo.org/records/7860751)).

| | |
|---|---|
| Capteur | DJI Phantom 4 Multispectral |
| Bandes | Blue, Green, Red, Red Edge, NIR, NDVI (+ NDRE, NDWI, GNDVI calculés → **9 canaux**) |
| Parcelles | 12 parcelles de blé (10–15, 22–27) |
| Sessions | 5 : S1 Émergence (mai), S2 Tallage, S3 Épiaison (juin), S4 Grain laiteux, S5 Grain pâteux (juillet) |
| Patches | 64 × 64 px, recouvrement 50 % → **610 180 patches**, dont **267 015 non ambigus** |
| Split | **par parcelle** : train = 9 parcelles (197 401 patches), val = 3 parcelles 13, 22, 23 (69 614 patches) |

Les images (≈ 15 Go) ne sont pas versionnées. Le téléchargement et l'arborescence attendue sont décrits dans [`data/README.md`](data/README.md).

<p align="center">
  <img src="results/figures/exploration/viz_spatial_plot_exemple.png" width="80%" alt="Exemple de parcelle">
  <br><em>Exemple de parcelle : composition RGB et fausses couleurs.</em>
</p>

## Pipeline

```mermaid
flowchart LR
    A[GeoTIFF UAV<br/>6 bandes × 60 images] --> B[NB1<br/>Exploration<br/>& nettoyage]
    B --> C[NB2<br/>Indices NDRE/NDWI/GNDVI<br/>9 canaux · patches 64×64]
    C --> D[NB3<br/>Weak labels NDWI<br/>split par parcelle]
    D --> E[NB4<br/>SimCLR + weak supervision<br/>SpectralCNN · 60 époques]
    E --> F[NB5<br/>Embeddings · t-SNE/UMAP<br/>ROC · cartes de stress]
```

## Les 5 notebooks

À exécuter **dans l'ordre**, depuis la racine du dépôt. Chaque notebook commence par un en-tête qui donne son objectif, ses entrées et ses sorties.

| # | Notebook | Rôle | Sorties principales |
|---|---|---|---|
| 1 | [`01_setup_exploration`](notebooks/01_setup_exploration.ipynb) | Environnement, inventaire des 60 GeoTIFF, nettoyage NoData, statistiques et visualisations des bandes | `output/` |
| 2 | [`02_preprocessing_indices_spectraux`](notebooks/02_preprocessing_indices_spectraux.ipynb) | NDRE / NDWI / GNDVI, normalisation par percentiles, découpage en patches, catalogue | `output_notebook2/` |
| 3 | [`03_weak_labels_dataset`](notebooks/03_weak_labels_dataset.ipynb) | Pseudo-étiquettes NDWI à double seuil, validation croisée avec le NDRE, augmentations SimCLR, split | `output_notebook3/` |
| 4 | [`04_modele_entrainement`](notebooks/04_modele_entrainement.ipynb) | Encodeur contrastif, perte NT-Xent + CE faible, entraînement AMP, checkpoints | `models/` |
| 5 | [`05_evaluation_visualisation`](notebooks/05_evaluation_visualisation.ipynb) | Comparaison des checkpoints, t-SNE/UMAP, cartes spatiales, métriques, figure de synthèse | `results/figures/evaluation/` |

Le code réutilisable des notebooks est regroupé dans le module [`src/agria`](src/agria).

## Méthode

### 1. Indices spectraux et normalisation

$$\text{NDWI}=\frac{G-NIR}{G+NIR},\quad \text{NDRE}=\frac{NIR-RE}{NIR+RE},\quad \text{GNDVI}=\frac{NIR-G}{NIR+G}$$

Les réflectances sont normalisées par les percentiles 2–98 % et les indices par les percentiles 1–99 %. Chaque patch est un tenseur **[9, 64, 64]**.

<p align="center">
  <img src="results/figures/preprocessing/viz_indices_spectraux.png" width="85%" alt="Indices spectraux">
  <br><em>Indices spectraux calculés sur une parcelle.</em>
</p>

### 2. Pseudo-étiquettes (weak labels)

Le NDWI moyen de chaque patch sert à générer une pseudo-étiquette avec un **double seuil et une zone grise** :

| NDWI brut | Étiquette |
|---|---|
| ≥ +0,08 (Green > NIR) | **1 — stress** |
| < −0,05 (NIR > Green) | **0 — sain** |
| entre les deux | −1 — ambigu (exclu) |

<p align="center">
  <img src="results/figures/weak_labels/viz_ndwi_brut_distribution.png" width="48%" alt="Distribution du NDWI">
  <img src="results/figures/weak_labels/viz_labels_par_session.png" width="48%" alt="Labels par session">
  <br><em>Distribution du NDWI brut avec les seuils (gauche) et répartition des pseudo-étiquettes par session (droite).</em>
</p>

<p align="center">
  <img src="results/figures/weak_labels/viz_validation_labels.png" width="80%" alt="Validation NDWI/NDRE">
  <br><em>Validation croisée des pseudo-étiquettes NDWI avec le NDRE.</em>
</p>

### 3. Modèle et entraînement

```
x [9×64×64] ──► SpectralCNN (4 blocs Conv-BN-ReLU) ──► h ∈ ℝ¹²⁸ ──┬─► ProjectionHead (MLP) ──► z ∈ ℝ⁶⁴  → NT-Xent
                                                                 └─► Linear(128→2)          → CE (weak labels)
```

$$\mathcal{L} = 0{,}7\,\mathcal{L}_{\text{NT-Xent}}(\tau = 0{,}5) + 0{,}3\,\mathcal{L}_{\text{CE}}$$

| Hyperparamètre | Valeur |
|---|---|
| Batch / époques | 128 / 60 |
| Optimiseur | Adam, lr = 1e-3, weight decay = 1e-4 |
| Scheduler | Cosine annealing (η_min = 1e-6) |
| Précision | AMP fp16, gradient clipping 1,0 |
| Échantillonnage | rééquilibrage des classes, batches groupés par GeoTIFF |
| Augmentations | flips, rotations 90°, bruit gaussien, cutout 16 px, jitter spectral |
| Matériel | NVIDIA RTX 4080 SUPER (16 Go) |

<p align="center">
  <img src="results/figures/weak_labels/viz_augmentations_simclr.png" width="80%" alt="Augmentations SimCLR">
  <br><em>Paires de vues augmentées utilisées par SimCLR.</em>
</p>

<p align="center">
  <img src="results/figures/training/viz_training_curves.png" width="85%" alt="Courbes d'entraînement">
  <br><em>Perte de validation aux checkpoints (époques 10 à 60).</em>
</p>

### 4. Choix du modèle : `last_model` (époque 60)

Le critère de choix n'est pas la perte de validation (minimale à l'époque 47, `best_model`) mais la **qualité de séparation des embeddings** (score de silhouette) :

| Checkpoint | Époque | Silhouette |
|---|:---:|:---:|
| checkpoint_ep10 | 10 | 0,232 |
| checkpoint_ep20 | 20 | 0,206 |
| checkpoint_ep30 | 30 | 0,413 |
| checkpoint_ep40 | 40 | 0,273 |
| best_model | 47 | 0,300 |
| **last_model** | **60** | **0,599** |

## Résultats

### Espace latent

<p align="center">
  <img src="results/figures/evaluation/fig1_embeddings_tsne_umap.png" width="100%" alt="t-SNE et UMAP">
  <br><em>t-SNE et UMAP des embeddings, colorés par pseudo-étiquette (sain/stress) et par stade phénologique.</em>
</p>

### Métriques quantitatives

<p align="center">
  <img src="results/figures/evaluation/fig4_metriques_quantitatives.png" width="100%" alt="Métriques">
  <br><em>Matrice de confusion, courbe ROC (AUC = 0,989) et silhouette par session.</em>
</p>

| Métrique | Valeur |
|---|:---:|
| Silhouette (embeddings, `last_model`) | **0,601** |
| ROC-AUC | **0,989** |
| F1-score (classe stress) | **0,878** |
| Accuracy | 0,940 |
| Précision | 0,968 |
| Rappel | 0,804 |

Le détail est dans [`results/metrics.json`](results/metrics.json).

> **Note sur la silhouette.** 0,593 dans le mémoire, 0,601 en réexécutant le notebook 5 sans graine fixe (sous-échantillon aléatoire de 5 000 patches). La graine est désormais fixée (`SEED = 42`) dans le notebook 5 et dans [`scripts/compute_silhouette.py`](scripts/compute_silhouette.py), qui permet d'obtenir une valeur reproductible.

### Cartes spatiales de stress

<p align="center">
  <img src="results/figures/evaluation/fig3_cartes_stress_spatiales.png" width="90%" alt="Cartes de stress">
  <br><em>Parcelle 13 (validation), deux sessions : image RGB, probabilité de stress par patch et superposition (rouge : P > 60 %, vert : P < 40 %).</em>
</p>

### Dynamique temporelle

<p align="center">
  <img src="results/figures/evaluation/fig5_evolution_temporelle_stress.png" width="49%" alt="Évolution temporelle">
  <img src="results/figures/evaluation/fig2_trajectoires_phenologiques.png" width="49%" alt="Trajectoires phénologiques">
  <br><em>Taux de patches prédits « stress » par parcelle et par session (gauche) ; trajectoires S1 → S5 de chaque parcelle dans l'espace t-SNE (droite).</em>
</p>

## Limites et perspectives

- **Étiquettes faibles.** Les métriques mesurent l'accord avec les pseudo-étiquettes NDWI, pas avec une vérité terrain agronomique. Le NDWI fait aussi partie des canaux d'entrée, ce qui facilite cette tâche.
- **Ensemble d'évaluation.** ROC-AUC et F1 sont calculés sur les patches non ambigus de train **et** val. Une évaluation sur les seules 3 parcelles de validation donnerait une mesure plus stricte.
- **Checkpoints.** La silhouette et les embeddings viennent de `last_model` (époque 60). Le classifieur faible évalué dans le notebook 5 (ROC-AUC, F1) est celui de `best_model` (époque 47).
- **Stade S1.** À l'émergence, le couvert végétal est faible et le sol nu fait monter le NDWI. Le taux de « stress » très élevé en S1 (≈ 94 %) peut donc relever en partie de ce stade phénologique plutôt que d'un vrai déficit hydrique.
- **Perspectives.** Mesures terrain (humidité du sol, potentiel hydrique), données thermiques, backbone pré-entraîné plus profond, évaluation sur d'autres saisons et sites.

## Installation

```bash
git clone https://github.com/Ali-Abbou-Oussama/agria-wheat-water-stress.git
cd agria-wheat-water-stress
python -m venv .venv
# Windows : .venv\Scripts\activate   |   Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt
# GPU : installer torch/torchvision avec la bonne version CUDA (voir pytorch.org)
```

## Utilisation

1. Télécharger les données et les placer dans `dataset/wheat/` (voir [`data/README.md`](data/README.md)).
2. Lancer `jupyter notebook` depuis la racine du dépôt et exécuter les notebooks 01 → 05 dans l'ordre.
3. Pour réutiliser le modèle entraîné :

```python
import sys; sys.path.append("src")
import torch
from agria.model import load_model
from agria.preprocessing import charger_image_9bandes, extraire_patch

model = load_model("models/last_model.pth", device="cpu")
img = charger_image_9bandes("dataset/wheat/13/13_07-12.tif")          # [9, H, W]
x = torch.from_numpy(extraire_patch(img, row=0, col=0))[None]          # [1, 9, 64, 64]
h, z, logits = model(x)
p_stress = torch.softmax(logits, dim=1)[0, 1].item()
```

## Structure du dépôt

```
agria-wheat-water-stress/
├── notebooks/            # pipeline en 5 étapes (01 → 05)
├── src/agria/            # code réutilisable
│   ├── config.py         #   chemins relatifs et hyperparamètres
│   ├── preprocessing.py  #   GeoTIFF, indices, normalisation, patches, weak labels
│   ├── dataset.py        #   Dataset PyTorch, augmentations SimCLR, sampler
│   ├── model.py          #   SpectralCNN, ProjectionHead, ContrastiveEncoder
│   ├── losses.py         #   NT-Xent, perte combinée
│   └── utils.py          #   métriques, silhouette, SimilarityAnalyzer
├── models/               # last_model.pth (époque 60, ~1 Mo)
├── results/
│   ├── figures/          # exploration, preprocessing, weak_labels, training, evaluation
│   ├── metrics.json
│   └── split_train_val.json
├── data/README.md        # source et arborescence des données
├── docs/                 # mémoire, présentation, captures de la plateforme
├── requirements.txt
└── LICENSE
```

## Auteurs et encadrement

**Auteurs**
- **Oussama ALI ABBOU** — [@Ali-Abbou-Oussama](https://github.com/Ali-Abbou-Oussama)
- **Islam ROUBACHE**

**Encadrant**
- **Mohamed KECHAR**

## Licence

Code publié sous licence [MIT](LICENSE). Les données restent soumises à la licence de leurs auteurs (voir [Zenodo](https://zenodo.org/records/7860751)).

## Contact

Oussama ALI ABBOU — via [GitHub](https://github.com/Ali-Abbou-Oussama) ou une *issue* sur ce dépôt.

---

## English summary

**Agria** detects **water stress in wheat** from **UAV multispectral imagery** with almost no manual labels. A lightweight **SpectralCNN** encoder (268k parameters, 9 input channels: 6 raw bands plus NDRE, NDWI and GNDVI) is trained with **SimCLR (NT-Xent, τ = 0.5)** combined with **weak supervision** from NDWI-based pseudo-labels (loss = 0.7 · contrastive + 0.3 · weak CE). The data are 12 wheat plots × 5 phenological sessions from the East Kazakhstan UAV dataset (Maulit et al., 2023), cut into 64 × 64 patches with a plot-wise train/val split.

The retained model is `last_model` (epoch 60), chosen for embedding quality: **silhouette 0.601, ROC-AUC 0.989, F1 0.878**. The pipeline is organised as five notebooks (exploration → spectral indices → weak labels → training → evaluation) plus a reusable `src/agria` package. The metrics measure agreement with NDWI pseudo-labels, not field-measured stress; see *Limites et perspectives*.
