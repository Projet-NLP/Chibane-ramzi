"""
Entraînement et évaluation des 5 classifieurs sur le TF-IDF.

Pour chaque modèle, les paramètres sont choisis par validation croisée à 5 plis
sur le train seulement (le test et la validation ne servent jamais à choisir).

A. train / test, 2/3 - 1/3 (colonne split du prétraitement)
B. validation : le train est lui-même coupé en 2/3 (apprentissage) et 1/3 (validation), par livre

Les métriques sont calculées pour la classe positive = le 2e thème par ordre alphabétique
(philosophie). Résultats dans results/tables/ et results/figures/
"""
import csv
import itertools
import os
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from src.vectorization.vectorize_tfidf import charger_corpus, separer_train_test, vectoriser

INPUT = "data/processed/student_2_preprocessed.jsonl"
OUT_DIR = "results"
SEED = 42
N_PLIS = 5          # plis de la validation croisée sur le train (choix des paramètres)
TEST_SIZE = 1 / 3
STUDENT_ID = "student_2"
REPRESENTATION = "tfidf"

METRIQUES = ["accuracy", "precision", "recall", "f1"]


# paramètres testés pour chaque modèle (les valeurs les plus simples d'abord :
# à score égal, c'est la première combinaison qui est gardée)
GRILLES = {
    "SVM": {"C": [0.1, 1, 10]},
    "Decision Tree": {"max_depth": [2, 3, 5, None], "min_samples_leaf": [3, 2, 1],
                      "min_samples_split": [6, 4, 2], "criterion": ["gini", "entropy"]},
    "Random Forest": {"max_depth": [3, 5, None], "min_samples_leaf": [2, 1]},
    "KNN": {"n_neighbors": [7, 5, 3, 1]},
    "Logistic Regression": {"C": [0.1, 1, 10, 100]},
}


def creer_modele(nom, params):
    if nom == "SVM":
        return LinearSVC(max_iter=10000, random_state=SEED, **params)
    if nom == "Decision Tree":
        return DecisionTreeClassifier(random_state=SEED, **params)
    if nom == "Random Forest":
        return RandomForestClassifier(n_estimators=200, random_state=SEED, **params)
    if nom == "KNN":
        return KNeighborsClassifier(metric="cosine", algorithm="brute", **params)
    return LogisticRegression(max_iter=1000, random_state=SEED, **params)


def faire_plis(docs, n_plis):
    # chaque thème est mélangé puis réparti entre les plis (chaque pli garde les 2 thèmes)
    hasard = random.Random(SEED)
    plis = [[] for _ in range(n_plis)]
    for theme in sorted({d["theme"] for d in docs}):
        livres = sorted((d for d in docs if d["theme"] == theme), key=lambda d: d["id"])
        hasard.shuffle(livres)
        for i, livre in enumerate(livres):
            plis[i % n_plis].append(livre)
    return plis


def moyenne(valeurs):
    return sum(valeurs) / len(valeurs)


def accuracy(y_vrai, y_pred):
    return sum(1 for v, p in zip(y_vrai, y_pred) if v == p) / len(y_vrai)


def choisir_parametres(train):
    """Validation croisée à 5 plis sur le train : renvoie {modèle: (paramètres, score moyen)}."""
    plis = faire_plis(train, N_PLIS)
    donnees = []
    for k in range(N_PLIS):
        sous_train = [d for i, pli in enumerate(plis) if i != k for d in pli]
        X_a, X_b, _, _ = vectoriser([d["tokens"] for d in sous_train], [d["tokens"] for d in plis[k]])
        donnees.append((np.array(X_a), [d["theme"] for d in sous_train],
                        np.array(X_b), [d["theme"] for d in plis[k]]))

    choix = {}
    for nom, grille in GRILLES.items():
        meilleur = (None, -1)
        for valeurs in itertools.product(*grille.values()):
            params = dict(zip(grille, valeurs))
            scores = [accuracy(y_b, creer_modele(nom, params).fit(X_a, y_a).predict(X_b))
                      for X_a, y_a, X_b, y_b in donnees]
            if moyenne(scores) > meilleur[1]:
                meilleur = (params, moyenne(scores))
        choix[nom] = meilleur
    return choix


def matrice_confusion(y_vrai, y_pred, labels):
    # lignes = thème réel, colonnes = thème prédit
    matrice = [[0, 0], [0, 0]]
    for vrai, pred in zip(y_vrai, y_pred):
        matrice[labels.index(vrai)][labels.index(pred)] += 1
    return matrice


def calculer_metriques(matrice):
    # classe positive = labels[1], donc matrice = [[vn, fp], [fn, vp]]
    (vn, fp), (fn, vp) = matrice
    accuracy = (vn + vp) / (vn + fp + fn + vp)
    precision = vp / (vp + fp) if vp + fp > 0 else 0
    recall = vp / (vp + fn) if vp + fn > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0
    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1}


def entrainer_et_tester(train, test, labels):
    """Paramètres choisis sur le train, TF-IDF sur le train, puis les 5 modèles. Une ligne par modèle."""
    choix = choisir_parametres(train)
    X_train, X_test, vocabulaire, idf = vectoriser([d["tokens"] for d in train], [d["tokens"] for d in test])
    y_train = [d["theme"] for d in train]
    y_test = [d["theme"] for d in test]

    resultats = []
    for nom, (params, score_cv) in choix.items():
        modele = creer_modele(nom, params)
        debut = time.perf_counter()
        modele.fit(X_train, y_train)
        temps_train = time.perf_counter() - debut
        debut = time.perf_counter()
        y_pred = list(modele.predict(X_test))
        temps_predict = time.perf_counter() - debut

        # score sur le train : accuracy du modèle sur les livres qui ont servi à l'entraîner
        y_pred_train = list(modele.predict(X_train))
        train_score = accuracy(y_train, y_pred_train)

        matrice = matrice_confusion(y_test, y_pred, labels)
        ligne = {"model": nom, "representation": REPRESENTATION, "student_id": STUDENT_ID}
        ligne.update(calculer_metriques(matrice))
        ligne["train_score"] = train_score
        ligne["test_score"] = ligne["accuracy"]
        ligne["cv_score"] = score_cv
        ligne["best_params"] = ", ".join(f"{k}={v}" for k, v in params.items())
        ligne["complexite"] = ""
        if nom == "Decision Tree":
            ligne["complexite"] = f"profondeur {modele.get_depth()}, {modele.get_n_leaves()} feuilles"
        ligne.update({"train_time_s": temps_train, "predict_time_s": temps_predict,
                      "n_train": len(train), "n_test": len(test), "n_features": len(vocabulaire),
                      "confusion": matrice, "y_pred": y_pred})
        resultats.append(ligne)
        print(f"{nom:<20} cv={score_cv:.3f}  train_score={train_score:.3f}  test_score={ligne['accuracy']:.3f}  "
              f"F1={ligne['f1']:.3f}  {ligne['best_params']}  {ligne['complexite']}")
    return resultats, vocabulaire


def decouper_validation(train):
    # même découpage que le prétraitement : par livre et par thème, 2/3 - 1/3
    sous_train, validation = [], []
    for theme in sorted({d["theme"] for d in train}):
        livres = sorted((d for d in train if d["theme"] == theme), key=lambda d: d["id"])
        random.Random(SEED).shuffle(livres)
        n_val = max(1, round(len(livres) * TEST_SIZE))
        validation += livres[:n_val]
        sous_train += livres[n_val:]
    return sous_train, validation


def graphique_metriques(noms_modeles, valeurs, titre, fichier):
    # valeurs : {nom de la métrique: une valeur par modèle}
    plt.figure(figsize=(11, 5))
    largeur = 0.2
    for i, (nom_metrique, v) in enumerate(valeurs.items()):
        positions = [j + (i - 1.5) * largeur for j in range(len(noms_modeles))]
        plt.bar(positions, v, largeur, label=nom_metrique)
    plt.xticks(range(len(noms_modeles)), noms_modeles)
    plt.ylim(0, 1.1)
    plt.ylabel("Score")
    plt.title(titre)
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=4)
    plt.grid(axis="y", alpha=0.3)
    plt.savefig(fichier, dpi=150, bbox_inches="tight")
    plt.close()


def graphique_scores(resultats, titre, fichier):
    # barres côte à côte : score sur le train et score sur le test (ou la validation)
    noms = [r["model"] for r in resultats]
    positions = range(len(noms))
    plt.figure(figsize=(9, 5))
    plt.bar([p - 0.2 for p in positions], [r["train_score"] for r in resultats], 0.4, label="train_score")
    plt.bar([p + 0.2 for p in positions], [r["test_score"] for r in resultats], 0.4, label="test_score")
    plt.xticks(list(positions), noms)
    plt.ylim(0, 1.1)
    plt.ylabel("Accuracy")
    plt.title(titre)
    plt.legend(loc="lower right")
    plt.grid(axis="y", alpha=0.3)
    plt.savefig(fichier, dpi=150, bbox_inches="tight")
    plt.close()


def graphique_confusions(matrices, labels, fichier):
    plt.figure(figsize=(12, 7))
    for i, (nom, matrice) in enumerate(matrices.items()):
        plt.subplot(2, 3, i + 1)
        plt.imshow(matrice, cmap="Blues")
        maximum = max(max(ligne) for ligne in matrice)
        for a in range(2):
            for b in range(2):
                couleur = "white" if matrice[a][b] > maximum / 2 else "black"
                plt.text(b, a, str(matrice[a][b]), ha="center", va="center", fontsize=13, color=couleur)
        plt.xticks(range(2), labels, rotation=30)
        plt.yticks(range(2), labels)
        plt.xlabel("Thème prédit")
        plt.ylabel("Thème réel")
        plt.title(nom)
    plt.tight_layout()
    plt.savefig(fichier, dpi=150)
    plt.close()


def donnees_graphique(lignes):
    noms = {"Accuracy": "accuracy", "Precision": "precision", "Recall": "recall", "F1": "f1"}
    return {nom: [l[cle] for l in lignes] for nom, cle in noms.items()}


def ecrire_csv(fichier, lignes, colonnes):
    with open(fichier, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(colonnes)
        for ligne in lignes:
            writer.writerow([round(ligne[c], 4) if isinstance(ligne[c], float) else ligne[c] for c in colonnes])


def main():
    docs = charger_corpus(INPUT)
    train, test = separer_train_test(docs)
    labels = sorted({d["theme"] for d in docs})
    print(f"{len(docs)} documents : train {len(train)} / test {len(test)} | thèmes : {labels}")
    print(f"Classe positive pour precision / recall / F1 : {labels[1]}")

    os.makedirs(os.path.join(OUT_DIR, "tables"), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "figures"), exist_ok=True)
    table = lambda nom: os.path.join(OUT_DIR, "tables", f"{STUDENT_ID}_{REPRESENTATION}_{nom}")
    figure = lambda nom: os.path.join(OUT_DIR, "figures", f"{STUDENT_ID}_{REPRESENTATION}_{nom}")

    # A. train / test
    print("\n=== A. Train / test ===")
    resultats, vocabulaire = entrainer_et_tester(train, test, labels)
    noms_modeles = [r["model"] for r in resultats]

    colonnes = ["model", "representation", "student_id"] + METRIQUES + ["train_score", "test_score", "cv_score", "best_params", "complexite"] + \
               ["train_time_s", "predict_time_s", "n_train", "n_test", "n_features"]
    ecrire_csv(table("results.csv"), resultats, colonnes)
    with open(table("predictions.csv"), "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "y_true"] + noms_modeles)
        for i, d in enumerate(test):
            writer.writerow([d["id"], d["theme"]] + [r["y_pred"][i] for r in resultats])

    graphique_metriques(noms_modeles, donnees_graphique(resultats),
                        f"TF-IDF, train/test ({len(test)} livres de test, {len(vocabulaire)} termes)",
                        figure("comparison_metrics.png"))
    graphique_scores(resultats, "TF-IDF : score train et score test", figure("train_vs_test.png"))
    graphique_confusions({r["model"]: r["confusion"] for r in resultats}, labels, figure("confusion_matrices.png"))

    # B. validation : le train est coupé en 2/3 - 1/3
    sous_train, validation = decouper_validation(train)
    print(f"\n=== B. Validation (train {len(sous_train)} / validation {len(validation)}) ===")
    res_val, vocab_val = entrainer_et_tester(sous_train, validation, labels)
    ecrire_csv(table("results_val.csv"), res_val, colonnes)
    graphique_metriques(noms_modeles, donnees_graphique(res_val),
                        f"TF-IDF, validation ({len(validation)} livres, {len(vocab_val)} termes)",
                        figure("comparison_metrics_val.png"))
    graphique_scores(res_val, "TF-IDF : score train et score validation", figure("train_vs_val.png"))
    graphique_confusions({r["model"]: r["confusion"] for r in res_val}, labels, figure("confusion_matrices_val.png"))

    print(f"\nRésultats dans {OUT_DIR}/")


if __name__ == "__main__":
    main()
