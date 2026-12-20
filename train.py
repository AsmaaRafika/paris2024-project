import joblib
import pandas as pd
import wandb
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from xgboost import XGBClassifier

PROJECT = "paris2024-ml"
NUM = ["age", "height", "taille_connue", "nb_athletes_pays"]
CAT = ["gender", "discipline", "country_code"]

df = pd.read_csv("data/athletes_clean.csv")
X, y = df[NUM + CAT], df["a_medaille"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)


def construire_modele(cfg):
    scale = cfg["model"] == "logreg"
    prep = ColumnTransformer([
        ("num", StandardScaler() if scale else "passthrough", NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
    ])
    if cfg["model"] == "logreg":
        clf = LogisticRegression(C=cfg["C"], max_iter=1000, class_weight="balanced")
    elif cfg["model"] == "rf":
        clf = RandomForestClassifier(
            n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"],
            min_samples_leaf=cfg["min_samples_leaf"],
            class_weight="balanced", random_state=42, n_jobs=-1)
    else:
        clf = XGBClassifier(
            n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"],
            learning_rate=cfg["learning_rate"],
            scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
            eval_metric="logloss", random_state=42)
    return Pipeline([("prep", prep), ("clf", clf)])


def train(config=None):
    with wandb.init(project=PROJECT, config=config, job_type="train") as run:
        cfg = dict(run.config)
        modele = construire_modele(cfg)
        modele.fit(X_train, y_train)

        pred = modele.predict(X_test)
        proba = modele.predict_proba(X_test)[:, 1]
        acc = accuracy_score(y_test, pred)
        f1 = f1_score(y_test, pred)
        auc = roc_auc_score(y_test, proba)

        wandb.log({"accuracy": acc, "f1": f1, "roc_auc": auc})
        wandb.log({"confusion_matrix": wandb.plot.confusion_matrix(
            y_true=y_test.tolist(), preds=pred.tolist(),
            class_names=["Pas de médaille", "Médaille"])})

        chemin = f"model/model_{run.id}.pkl"
        joblib.dump(modele, chemin)
        art = wandb.Artifact("olympic-medal-model", type="model",
                             metadata={"roc_auc": auc, "f1": f1, **cfg})
        art.add_file(chemin, name="model.pkl")
        run.log_artifact(art)
        return auc, modele


if __name__ == "__main__":
    configs = [
        {"model": "logreg", "C": 1.0},
        {"model": "rf", "n_estimators": 200, "max_depth": None, "min_samples_leaf": 1},
        {"model": "rf", "n_estimators": 300, "max_depth": 12, "min_samples_leaf": 3},
        {"model": "xgb", "n_estimators": 300, "max_depth": 6, "learning_rate": 0.1},
    ]
    meilleur_auc, meilleur_modele = 0, None
    for cfg in configs:
        auc, modele = train(cfg)
        print(cfg, "-> ROC-AUC =", round(auc, 3))
        if auc > meilleur_auc:
            meilleur_auc, meilleur_modele = auc, modele

    joblib.dump(meilleur_modele, "model/model.pkl")
    print("Meilleur modèle sauvegardé dans model/model.pkl, AUC =", round(meilleur_auc, 3))