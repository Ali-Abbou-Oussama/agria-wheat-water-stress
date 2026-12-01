# Données

Les images ne sont **pas versionnées** (60 GeoTIFF, ≈ 15 Go, 200 à 320 Mo par fichier).

## Source

**A Multispectral UAV Imagery Dataset of Wheat, Soybean and Barley Crops in East Kazakhstan**
Maulit A., Nugumanova A., Apayev K., Baiburin Y., Sutula M. — *Data*, 2023, 8(5), 88.
DOI : [10.3390/data8050088](https://doi.org/10.3390/data8050088) — Données : [Zenodo, record 7860751](https://zenodo.org/records/7860751)

- Drone DJI Phantom 4 Multispectral, saison 2022, Kazakhstan oriental
- 6 bandes par GeoTIFF : Blue, Green, Red, Red Edge, NIR, NDVI
- 5 sessions : 17-18 mai, 8-9 juin, 21-22 juin, 11-12 juillet, 25-26 juillet

Ce projet n'utilise que les **12 parcelles de blé** : 10–15 et 22–27.

## Arborescence attendue

À placer à la racine du dépôt :

```
dataset/
└── wheat/
    ├── 10/
    │   ├── 10_05-18.tif
    │   ├── 10_06-08.tif
    │   ├── 10_06-21.tif
    │   ├── 10_07-12.tif
    │   └── 10_07-25.tif
    ├── 11/
    └── ...  (12 parcelles × 5 dates = 60 fichiers)
```
