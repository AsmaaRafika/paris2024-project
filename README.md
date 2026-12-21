# 🏅 Paris 2024 : tableau de bord et prédiction de médailles

Application Gradio construite sur le dataset
[Paris 2024 Olympic Summer Games](https://www.kaggle.com/datasets/piterfm/paris-2024-olympic-summer-games) (Kaggle),
avec un modèle de Machine Learning et un suivi MLOps via Weights & Biases.

## Liens

- Application en ligne : Lancer l'application : voir la section Installation (lien temporaire, relancé pour la présentation)
- Projet W&B (entraînement) : https://forge.coreweave.com/wandb/meriemkhedir/paris2024-ml
- Projet W&B (monitoring) : https://forge.coreweave.com/wandb/meriemkhedir/paris2024-monitoring
- Vidéo de démonstration : https://drive.google.com/file/d/1Z3wnWgVa4Lf8AszfrQwDZZHTThp6ENUR/view?usp=sharing

>Le suivi W&B est présenté dans la vidéo de démonstration. Des captures sont dans `docs/`.

## Contenu de l'application

| Onglet | Contenu |
|---|---|
| Vue d'ensemble | KPIs, donut des médailles, Top 10 des pays |
| Global & Continental | carte choroplèthe, sunburst Continent → Pays → Sport → Médaille, barres groupées |
| Athlètes | recherche avec carte de profil, violin plot des âges, répartition par genre |
| Compétition & Calendrier | Gantt des disciplines, carte des sites |
| 🤖 IA | prédiction de médaille avec probabilité, explication et feedback 👍/👎 |

Les filtres globaux (pays, sport, type de médaille) mettent à jour les onglets.

## Le modèle

**Problème :** prédire si un athlète obtient une médaille (classification binaire, 18,6 % de médaillés).
**Variables :** âge, taille, genre, discipline, pays, taille de la délégation.

### Données
- Poids ignoré : manquant pour 97 % des athlètes.
- Taille manquante pour 54 % : imputée par la médiane (discipline, genre) et indicateur `taille_connue`.
- Coordonnées des sites saisies à la main (approximatives), absentes du dataset.
- Pas de photos d'athlètes dans les données : la carte profil affiche les initiales.

### Résultats (split aléatoire 80/20)

| Modèle | ROC-AUC | F1 |
|---|---|---|
| Régression logistique | 0,738 | 0,442 |
| Random Forest (200 arbres) | **0,864** | **0,672** |
| XGBoost | 0,829 | 0,550 |

Un sweep W&B de 12 runs (Random Forest) donne au mieux 0,868.

### Limites (à lire)

1. **Les scores sont optimistes.** Avec un split par groupes (pays + discipline jamais vus à l'entraînement), le ROC-AUC tombe à **0,613** (Random Forest) et **0,600** (régression logistique). Les coéquipiers ont presque toujours le même résultat : le modèle reconnaît surtout des équipes déjà vues.
2. **Le sweep récompense la mémorisation** : les meilleurs scores viennent des arbres les plus profonds.
3. Les probabilités ne sont **pas calibrées** (`class_weight="balanced"`).
4. L'explication affichée est une **approximation par substitution**, pas SHAP.
5. Le modèle décrit Paris 2024 : il ne prédit pas de futurs résultats.

## MLOps (Weights & Biases)

- **Suivi d'expériences :** 4 runs manuels + 12 runs de sweep.
- **Artifacts et Model Registry :** modèles versionnés ; Random Forest (ROC-AUC 0,8638) lié au registre `medal-classifier`, collection `olympic-medal-predictor`.
- **Monitoring :** chaque prédiction est loguée (probabilité, latence, entrées, feedback). Latence totale (prédiction + explication) d'environ 250 à 500 ms.

Captures : `docs/runs.png`, `docs/sweep.png`, `docs/registry.png`, `docs/monitoring.png`.
![Sweep](docs/sweep2.png)
![Monitoring](docs/monitoring.png)

## Installation

```bash
git clone https://github.com/AsmaaRafika/paris2024-project.git
cd paris2024-project
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Pour le monitoring : `wandb login` avant de lancer l'application (sans compte, l'app fonctionne mais le suivi est désactivé).

Réentraîner : `python train.py`, puis `python sweep.py`.

## Structure

```
app.py          application Gradio
train.py        entraînement + W&B
sweep.py        recherche d'hyperparamètres
simulate.py     génère du trafic pour le monitoring
notebooks/      exploration et nettoyage
data/           CSV (Kaggle) et athletes_clean.csv
model/          modèle final (model.pkl)
docs/           captures d'écran
```