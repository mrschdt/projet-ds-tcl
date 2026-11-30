# Données

Les données ne sont pas versionnées : le fichier bus dépasse 500 Mo, au-delà de la limite de 100 Mo par fichier imposée par GitHub. Chaque membre les place en local dans ce dossier.

## data/raw/

Copier le dossier `validation_individuelle` du projet sans le renommer :

```
data/raw/validation_individuelle/
  bus_indiv_15min/bus_indiv_15min.csv            (environ 530 Mo)
  subway_indiv_15min/subway_indiv_15min.csv      (environ 3 Mo)
  tramway_indiv_15min/tramway_indiv_15min.csv    (environ 86 Mo)
  ref_subway.csv
  ref_tram_bus.csv
```

Validations billettiques TCL agrégées au quart d'heure, du 1er novembre 2019 au 30 mars 2020. Les fichiers `ref_*.csv` donnent les coordonnées des arrêts.

## data/processed/

Fichiers produits par les notebooks 01 et 02. Ne pas les modifier à la main : les régénérer en relançant les notebooks.
