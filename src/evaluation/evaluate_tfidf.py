"""
Entraînement et évaluation des 5 classifieurs sur le TF-IDF.

A. train / test, 2/3 - 1/3 (colonne split du prétraitement)
B. validation : le train est lui-même coupé en 2/3 (apprentissage) et 1/3 (validation), par livre

Les métriques sont calculées pour la classe positive = le 2e thème par ordre alphabétique
(philosophie). Résultats dans results/tables/ et results/figures/
"""
import csv
import os
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from src.vectorization.vectorize_tfidf import charger_corpus, separer_train_test, vectoriser

INPUT = "data/processed/student_2_preprocessed.jsonl"
OUT_DIR = "results"
SEED = 42
TEST_SIZE = 1 / 3
STUDENT_ID = "student_2"
REPRESENTATION = "tfidf"

METRIQUES = ["accuracy", "precision", "recall", "f1"]


def creer_modeles():
    return {
        "SVM": LinearSVC(C=1.0, max_iter=10000, random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=SEED),
        "KNN": KNeighborsClassifier(n_neighbors=5, metric="cosine", algorithm="brute"),
        "Logistic Regression": LogisticRegression(C=10.0, max_iter=1000, random_state=SEED),
    }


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
    """TF-IDF sur le train, puis les 5 modèles. Une ligne de résultats par modèle."""
    X_train, X_test, vocabulaire, idf = vectoriser([d["tokens"] for d in train], [d["tokens"] for d in test])
    y_train = [d["theme"] for d in train]
    y_test = [d["theme"] for d in test]

    resultats = []
    for nom, modele in creer_modeles().items():
        debut = time.perf_counter()
        modele.fit(X_train, y_train)
        temps_train = time.perf_counter() - debut
        debut = time.perf_counter()
        y_pred = list(modele.predict(X_test))
        temps_predict = time.perf_counter() - debut

        matrice = matrice_confusion(y_test, y_pred, labels)
        ligne = {"model": nom, "representation": REPRESENTATION, "student_id": STUDENT_ID}
        ligne.update(calculer_metriques(matrice))
        ligne.update({"train_time_s": temps_train, "predict_time_s": temps_predict,
                      "n_train": len(train), "n_test": len(test), "n_features": len(vocabulaire),
                      "confusion": matrice, "y_pred": y_pred})
        resultats.append(ligne)
        print(f"{nom:<20} accuracy={ligne['accuracy']:.3f}  F1={ligne['f1']:.3f}  "
              f"train={temps_train:.2f}s  predict={temps_predict:.3f}s")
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

    colonnes = ["model", "representation", "student_id"] + METRIQUES + \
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
    graphique_confusions({r["model"]: r["confusion"] for r in resultats}, labels, figure("confusion_matrices.png"))

    # B. validation : le train est coupé en 2/3 - 1/3
    sous_train, validation = decouper_validation(train)
    print(f"\n=== B. Validation (train {len(sous_train)} / validation {len(validation)}) ===")
    res_val, vocab_val = entrainer_et_tester(sous_train, validation, labels)
    ecrire_csv(table("results_val.csv"), res_val, colonnes)
    graphique_metriques(noms_modeles, donnees_graphique(res_val),
                        f"TF-IDF, validation ({len(validation)} livres, {len(vocab_val)} termes)",
                        figure("comparison_metrics_val.png"))
    graphique_confusions({r["model"]: r["confusion"] for r in res_val}, labels, figure("confusion_matrices_val.png"))

    print(f"\nRésultats dans {OUT_DIR}/")


if __name__ == "__main__":
    main()
