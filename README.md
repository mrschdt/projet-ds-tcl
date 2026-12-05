# Profils de fréquentation des stations de tramway TCL

Projet du module *Data Science : Principles and Applications* (ENTPE).

Objectif : regrouper les stations de tramway lyonnaises selon la forme de leur profil journalier de validations, à partir des données billettiques TCL agrégées au quart d'heure (1er novembre 2019 au 30 mars 2020).

## Répartition

| Lot | Responsable | Notebook | Partie du rapport |
|---|---|---|---|
| 1. Données et préparation | | `01_preparation_donnees.ipynb` | Data and assumptions |
| 2. Analyse exploratoire | Younick | `02_analyse_exploratoire.ipynb` | Exploratory Data Analysis and Feature Construction |
| 3. Machine Learning | Marius | `03_clustering.ipynb` | Machine Learning Methods |
| 4. Évaluation et interprétation | | `04_evaluation.ipynb` | Results, Evaluation, Discussion and Conclusion |

## Organisation du dépôt

```
data/
  raw/validation_individuelle/   données d'origine (non versionnées, voir data/README.md)
  processed/                     fichiers produits par les notebooks (non versionnés)
notebooks/                       un notebook par lot, à exécuter dans l'ordre
src/                             fonctions partagées (graphiques, clustering, utilitaires)
results/                         figures et tableaux retenus pour le rapport (versionnés)
requirements.txt
```

## Installation

1. Cloner le dépôt :
   ```
   git clone <url-du-depot>
   ```
2. Copier le dossier `validation_individuelle` du projet dans `data/raw/` (détails dans `data/README.md`).
3. Créer un environnement virtuel et installer les dépendances :
   ```
   python -m venv .venv
   .venv\Scripts\activate          # Windows
   source .venv/bin/activate       # macOS
   pip install -r requirements.txt
   ```
4. Activer l'effacement automatique des sorties de notebooks au moment du commit (une fois par clone) :
   ```
   nbstripout --install
   ```

## Enchaînement des notebooks

| Notebook | Lit | Produit |
|---|---|---|
| 01 | `data/raw/validation_individuelle/` | `data/processed/tramway_clean.csv`, `data/processed/tramway_stations.csv` |
| 02 | `tramway_clean.csv` | `data/processed/profils_journaliers_semaine.csv` |
| 03 | `profils_journaliers_semaine.csv`, `tramway_stations.csv` | `results/clustering_labels.csv` (étiquettes de chaque station pour chaque configuration), `results/clustering_configurations.csv` (indices de qualité) |
| 04 | sorties du 03 | tableaux de comparaison, figures |

`data/processed/` n'est pas versionné : chacun le régénère en exécutant les notebooks dans l'ordre. Le notebook 01 charge aussi le fichier bus (environ 500 Mo), ce qui prend quelques minutes.

## Règles de travail

- Une branche par membre : `m1-donnees`, `m2-exploration`, `m3-clustering`, `m4-evaluation`. Chacun ne modifie que son notebook. Les fichiers communs (`src/`, `README.md`) se modifient par Pull Request.
- Avant de travailler, récupérer le travail des autres :
  ```
  git switch main
  git pull
  git switch m3-clustering
  git merge main
  ```
- Commits courts et fréquents, avec un message qui dit ce qui change (« Ajoute K-Means pour k de 2 à 8 »).
- Intégration dans `main` par Pull Request sur GitHub, relue par un autre membre.
- Vérifier `git status` avant chaque commit : aucune donnée (`data/`) ni environnement (`.venv/`) ne doit apparaître.
- Les figures destinées au rapport sont enregistrées dans `results/`, par exemple `plt.savefig(RESULTS / "profils_clusters.png", dpi=200)`.
