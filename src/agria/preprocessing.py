"""Lecture des GeoTIFF, indices spectraux, normalisation et extraction de patches.

Code repris des notebooks 02 à 04.
"""
from __future__ import annotations

import numpy as np

from .config import NODATA_SENTINEL, PATCH_SIZE


def charger_geotiff(filepath) -> np.ndarray:
    """Lit un GeoTIFF 6 bandes en float32 et remplace NoData / -9999 / bords noirs par NaN."""
    import rasterio  # import local : dépendance lourde

    with rasterio.open(filepath) as src:
        data = src.read().astype(np.float32)
        nd = src.nodata
    data[np.isinf(data)] = np.nan
    data[data == NODATA_SENTINEL] = np.nan
    if nd is not None:
        data[data == nd] = np.nan
    data[:, np.all(data == 0, axis=0)] = np.nan  # bords : toutes les bandes à 0
    return data


def calculer_indices(data: np.ndarray):
    """Calcule NDRE, NDWI (McFeeters) et GNDVI à partir des bandes brutes.

    Ordre des bandes : 0 Blue, 1 Green, 2 Red, 3 Red Edge, 4 NIR, 5 NDVI.
    """
    eps = 1e-8
    g, re, nir = data[1], data[3], data[4]
    ndre = np.clip((nir - re) / (nir + re + eps), -1, 1)
    ndwi = np.clip((g - nir) / (g + nir + eps), -1, 1)
    gndvi = np.clip((nir - g) / (nir + g + eps), -1, 1)
    return ndre, ndwi, gndvi


def normaliser_bande(b: np.ndarray, p_lo: float = 2, p_hi: float = 98) -> np.ndarray:
    """Normalisation min-max robuste par percentiles, NaN conservés."""
    v = b[~np.isnan(b)]
    if len(v) == 0:
        return np.zeros_like(b, dtype=np.float32)
    vmin, vmax = np.percentile(v, p_lo), np.percentile(v, p_hi)
    if (vmax - vmin) < 1e-8:
        n = np.zeros_like(b, dtype=np.float32)
    else:
        n = np.clip((b - vmin) / (vmax - vmin), 0.0, 1.0).astype(np.float32)
    n[np.isnan(b)] = np.nan
    return n


def normaliser_9bandes(data: np.ndarray, ndre, ndwi, gndvi) -> np.ndarray:
    """Empile 6 réflectances (percentiles 2–98) + 3 indices (percentiles 1–99) → [9, H, W]."""
    r = [normaliser_bande(data[i], 2, 98) for i in range(6)]
    r += [normaliser_bande(x, 1, 99) for x in (ndre, ndwi, gndvi)]
    return np.stack(r, axis=0)


def charger_image_9bandes(filepath) -> np.ndarray:
    """Pipeline complet : GeoTIFF → tenseur normalisé [9, H, W]."""
    data = charger_geotiff(filepath)
    return normaliser_9bandes(data, *calculer_indices(data))


def extraire_patch(img_9b: np.ndarray, row: int, col: int, ps: int = PATCH_SIZE) -> np.ndarray:
    """Extrait un patch [9, ps, ps] ; les NaN sont remplacés par la moyenne de la bande."""
    p = img_9b[:, row:row + ps, col:col + ps].copy()
    for b in range(p.shape[0]):
        m = np.isnan(p[b])
        if m.any():
            mv = float(np.nanmean(p[b]))
            p[b][m] = mv if not np.isnan(mv) else 0.0
    return p.astype(np.float32)


def weak_label(ndwi_brut: np.ndarray, seuil_stress: float, seuil_sain: float) -> np.ndarray:
    """Double seuil avec zone grise : 1 = stress, 0 = sain, -1 = ambigu."""
    labels = np.full(ndwi_brut.shape, -1, dtype=np.int64)
    labels[ndwi_brut >= seuil_stress] = 1
    labels[ndwi_brut < seuil_sain] = 0
    return labels
