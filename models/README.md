# Modèle retenu

`last_model.pth` — `ContrastiveEncoder` à l'**époque 60** (fin de l'entraînement), 268 546 paramètres.

| Champ | Contenu |
|---|---|
| `model_state` | poids (backbone SpectralCNN + tête de projection + classifieur faible) |
| `epoch` | 60 |

```python
from agria.model import load_model
model = load_model("models/last_model.pth", device="cpu")
h, z, logits = model(x)   # x : tenseur [B, 9, 64, 64] normalisé dans [0, 1]
```

Les autres checkpoints (`best_model.pth` à l'époque 47, `checkpoint_ep10` à `ep60`) ne sont pas versionnés.
