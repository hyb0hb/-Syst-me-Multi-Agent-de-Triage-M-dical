# Dossier `data/` — Datasets Kaggle & Données Locales

Les fichiers volumineux des datasets ne sont **pas suivis dans Git** (voir [`.gitignore`](../.gitignore)).

## Fonctionnalités disponibles sans télécharger les datasets

Les modèles pré-entraînés (`.keras` et `.joblib`) ainsi que les radiographies d'exemples (`static/samples/`) étant **inclus dans le dépôt**, les fonctionnalités suivantes marchent immédiatement après `git clone` :

- Serveur web et API REST (`python server.py` ou `docker compose up --build`)
- Les **4 presets cliniques** et l'**upload d'images** dans l'interface web
- L'historique des triages (`data/historique_triages.json`, créé automatiquement au premier triage)
- Le démonstrateur CLI avec images d'exemples (`python demo.py --sample pneumonia ...` / `--sample normal ...`)
- La suite complète des **23 tests** (`python -m unittest discover -s tests -v`)

---

## Installer les datasets Kaggle (optionnel)

Le téléchargement des datasets est uniquement nécessaire pour :
- Le **Mode aléatoire** dans l'interface web (`GET /api/random-case`, `GET /api/dataset-image`)
- La commande CLI `python demo.py --random 3`
- Le réentraînement des modèles (`agent_image/train_cnn.py` et `agent_clinique/train_rf.py`)

### 1. Téléchargement

1. **Chest X-Ray Images (Pneumonia)** : https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia
2. **Stroke Prediction Dataset** : https://www.kaggle.com/fedesoriano/stroke-prediction-dataset

### 2. Arborescence attendue

Placez les fichiers exactement selon la structure ci-dessous :

```text
data/
├── README.md
├── healthcare-dataset-stroke-data.csv
└── chest_xray/
    ├── train/
    │   ├── NORMAL/
    │   └── PNEUMONIA/
    ├── val/
    │   ├── NORMAL/
    │   └── PNEUMONIA/
    └── test/
        ├── NORMAL/
        └── PNEUMONIA/
```

> **Astuce lors de la décompression :** L'archive Kaggle contient parfois un sous-dossier imbriqué `chest_xray/chest_xray/`. Veillez à ce que `train/`, `val/` et `test/` se trouvent bien directement sous `data/chest_xray/`.
