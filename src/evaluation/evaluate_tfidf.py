"""
evaluate_tfidf.py : entraînement et évaluation des 5 classifieurs de Sabri et al. (2022)
sur la représentation TF-IDF faite à la main.

Les classifieurs viennent de scikit-learn. Le reste est écrit à la main :
TF-IDF (vectorize_tfidf.py), matrice de confusion, précision, rappel, F1, moyennes, graphiques.

Deux évaluations :
  A. train / test : colonne `split` du prétraitement (80 % / 20 % des livres de chaque thème)
  B. validation croisée simple : 5 plis par livre, thèmes répartis régulièrement.
     Le TF-IDF est recalculé dans chaque pli, avec les livres d'entraînement seulement.

Entrée : data/processed/student_2_preprocessed.jsonl
Sortie : results/tables/ et results/figures/ (fichiers student_2_tfidf_*)
"""
import csv
import json
import math
import os
import random
import time
from collections import Counter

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

# ---------------------------------------------------------------------
# Paramètres (à modifier ici)
# ---------------------------------------------------------------------
INPUT = "data/processed/student_2_preprocessed.jsonl"
OUT_DIR = "results"
SEED = 42
VALIDATION_CROISEE = True
N_PLIS = 5
STUDENT_ID = "student_2"
REPRESENTATION = "tfidf"


# ---------------------------------------------------------------------
# 1) Les 5 classifieurs de l'article (scikit-learn)
# ---------------------------------------------------------------------
def creer_modeles():
    return {
        "SVM": LinearSVC(C=1.0, max_iter=10000, random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=SEED),
        "KNN": KNeighborsClassifier(n_neighbors=5, metric="cosine", algorithm="brute"),
        "Logistic Regression": LogisticRegression(C=10.0, max_iter=1000, random_state=SEED),
    }


# ---------------------------------------------------------------------
# 2) Métriques écrites à la main
# ---------------------------------------------------------------------
def matrice_confusion(y_vrai, y_pred, labels):
    """Lignes = thème réel, colonnes = thème prédit."""
    compte = Counter(zip(y_vrai, y_pred))
    return [[compte[(reel, predit)] for predit in labels] for reel in labels]


def calculer_metriques(y_vrai, y_pred, labels):
    """Accuracy, puis précision, rappel et F1 en moyenne macro et weighted."""
    n = len(y_vrai)
    accuracy = sum(1 for a, b in zip(y_vrai, y_pred) if a == b) / n
    precisions, rappels, f1s, supports = [], [], [], []
    for classe in labels:
        vp = sum(1 for a, b in zip(y_vrai, y_pred) if a == classe and b == classe)
        fp = sum(1 for a, b in zip(y_vrai, y_pred) if a != classe and b == classe)
        fn = sum(1 for a, b in zip(y_vrai, y_pred) if a == classe and b != classe)
        precision = vp / (vp + fp) if vp + fp > 0 else 0
        rappel = vp / (vp + fn) if vp + fn > 0 else 0
        f1 = 2 * precision * rappel / (precision + rappel) if precision + rappel > 0 else 0
        precisions.append(precision)
        rappels.append(rappel)
        f1s.append(f1)
        supports.append(vp + fn)
    nb_classes = len(labels)
    return {
        "accuracy": accuracy,
        "precision_macro": sum(precisions) / nb_classes,
        "recall_macro": sum(rappels) / nb_classes,
        "f1_macro": sum(f1s) / nb_classes,
        "precision_weighted": sum(p * s for p, s in zip(precisions, supports)) / n,
        "recall_weighted": sum(r * s for r, s in zip(rappels, supports)) / n,
        "f1_weighted": sum(f * s for f, s in zip(f1s, supports)) / n,
    }


def moyenne(valeurs):
    return sum(valeurs) / len(valeurs)


def ecart_type(valeurs):
    m = moyenne(valeurs)
    return math.sqrt(sum((v - m) ** 2 for v in valeurs) / (len(valeurs) - 1))


METRIQUES = ["accuracy", "precision_macro", "recall_macro", "f1_macro",
             "precision_weighted", "recall_weighted", "f1_weighted"]


# ---------------------------------------------------------------------
# 3) Entraînement et test des 5 modèles sur un train / test donné
# ---------------------------------------------------------------------
def entrainer_et_tester(train, test, labels):
    """TF-IDF sur le train, puis les 5 modèles. Retourne les résultats, les prédictions, le vocabulaire et les modèles."""
    X_train, X_test, vocabulaire, idf = vectoriser([d["tokens"] for d in train], [d["tokens"] for d in test])
    y_train = [d["theme"] for d in train]
    y_test = [d["theme"] for d in test]

    resultats, predictions, modeles = [], {}, {}
    for nom, modele in creer_modeles().items():
        debut = time.perf_counter()
        modele.fit(X_train, y_train)
        temps_train = time.perf_counter() - debut
        debut = time.perf_counter()
        y_pred = list(modele.predict(X_test))
        temps_predict = time.perf_counter() - debut

        ligne = {"representation": REPRESENTATION, "model": nom}
        ligne.update(calculer_metriques(y_test, y_pred, labels))
        ligne.update({"train_time_s": temps_train, "predict_time_s": temps_predict,
                      "n_train": len(train), "n_test": len(test), "n_features": len(vocabulaire),
                      "seed": SEED, "student_id": STUDENT_ID})
        ligne["confusion"] = matrice_confusion(y_test, y_pred, labels)
        resultats.append(ligne)
        predictions[nom] = y_pred
        modeles[nom] = modele
        print(f"{nom:<20} accuracy={ligne['accuracy']:.3f}  F1 macro={ligne['f1_macro']:.3f}  "
              f"train={temps_train:.2f}s  predict={temps_predict:.3f}s")
    return resultats, predictions, vocabulaire, modeles


def termes_svm(modele, vocabulaire, k=20):
    """Mots les plus utilisés par le SVM pour chaque thème (contrôle visuel)."""
    mots = sorted(vocabulaire, key=vocabulaire.get)
    coef = modele.coef_[0]          # positif -> classes_[1], négatif -> classes_[0]
    ordre = sorted(range(len(mots)), key=lambda j: coef[j])
    return {modele.classes_[0]: [mots[j] for j in ordre[:k]],
            modele.classes_[1]: [mots[j] for j in ordre[::-1][:k]]}


# ---------------------------------------------------------------------
# 4) Validation croisée simple (par livre, thèmes répartis régulièrement)
# ---------------------------------------------------------------------
def faire_plis(docs, n_plis):
    """Répartit les livres de chaque thème, après mélange, dans n_plis groupes."""
    hasard = random.Random(SEED)
    plis = [[] for _ in range(n_plis)]
    for theme in sorted({d["theme"] for d in docs}):
        livres = [d for d in docs if d["theme"] == theme]
        hasard.shuffle(livres)
        for i, livre in enumerate(livres):
            plis[i % n_plis].append(livre)
    return plis


def validation_croisee(docs, labels):
    plis = faire_plis(docs, N_PLIS)
    lignes = []
    y_vrai_total = []
    y_pred_total = {}
    for k in range(N_PLIS):
        test = plis[k]
        train = [d for i, pli in enumerate(plis) if i != k for d in pli]
        print(f"\n--- pli {k + 1}/{N_PLIS} : {len(train)} livres train, {len(test)} livres test ---")
        resultats, predictions, _, _ = entrainer_et_tester(train, test, labels)
        y_vrai_total += [d["theme"] for d in test]
        for r in resultats:
            lignes.append({"model": r["model"], "fold": k, **{m: r[m] for m in METRIQUES}})
        for nom, y_pred in predictions.items():
            y_pred_total.setdefault(nom, []).extend(y_pred)

    resume = []
    for nom in y_pred_total:
        ligne = {"model": nom, "representation": REPRESENTATION, "student_id": STUDENT_ID, "cv_folds": N_PLIS}
        for m in METRIQUES:
            valeurs = [l[m] for l in lignes if l["model"] == nom]
            ligne[m + "_mean"] = moyenne(valeurs)
            ligne[m + "_std"] = ecart_type(valeurs)
        resume.append(ligne)
    matrices = {nom: matrice_confusion(y_vrai_total, y_pred, labels) for nom, y_pred in y_pred_total.items()}
    return lignes, resume, matrices


# ---------------------------------------------------------------------
# 5) Graphiques (matplotlib, comme au TP3)
# ---------------------------------------------------------------------
def graphique_metriques(noms_modeles, valeurs, erreurs, titre, fichier):
    """Barres groupées : accuracy, précision, rappel, F1 (macro) pour chaque modèle."""
    plt.figure(figsize=(11, 5))
    largeur = 0.2
    for i, (nom_metrique, v) in enumerate(valeurs.items()):
        positions = [j + (i - 1.5) * largeur for j in range(len(noms_modeles))]
        plt.bar(positions, v, largeur, label=nom_metrique, yerr=erreurs[nom_metrique] if erreurs else None, capsize=2)
    plt.xticks(range(len(noms_modeles)), noms_modeles)
    plt.ylim(0, 1.1)
    plt.ylabel("Score")
    plt.title(titre)
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=4)
    plt.grid(axis="y", alpha=0.3)
    plt.savefig(fichier, dpi=150, bbox_inches="tight")
    plt.close()


def graphique_confusions(matrices, labels, fichier):
    """Une matrice de confusion par modèle (lignes = thème réel, colonnes = thème prédit)."""
    plt.figure(figsize=(12, 7))
    for i, (nom, matrice) in enumerate(matrices.items()):
        plt.subplot(2, 3, i + 1)
        plt.imshow(matrice, cmap="Blues")
        maximum = max(max(ligne) for ligne in matrice)
        for a in range(len(labels)):
            for b in range(len(labels)):
                couleur = "white" if matrice[a][b] > maximum / 2 else "black"
                plt.text(b, a, str(matrice[a][b]), ha="center", va="center", fontsize=13, color=couleur)
        plt.xticks(range(len(labels)), labels, rotation=30)
        plt.yticks(range(len(labels)), labels)
        plt.xlabel("Thème prédit")
        plt.ylabel("Thème réel")
        plt.title(nom)
    plt.tight_layout()
    plt.savefig(fichier, dpi=150)
    plt.close()


def metriques_pour_graphique(lignes, suffixe=""):
    noms = {"Accuracy": "accuracy", "Précision (macro)": "precision_macro",
            "Rappel (macro)": "recall_macro", "F1 (macro)": "f1_macro"}
    return {nom: [l[cle + suffixe] for l in lignes] for nom, cle in noms.items()}


# ---------------------------------------------------------------------
# 6) Écriture des fichiers
# ---------------------------------------------------------------------
def ecrire_csv(fichier, lignes, colonnes):
    with open(fichier, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(colonnes)
        for ligne in lignes:
            writer.writerow([round(ligne[c], 4) if isinstance(ligne[c], float) else ligne[c] for c in colonnes])


# ---------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------
def main():
    random.seed(SEED)
    np.random.seed(SEED)
    docs = charger_corpus(INPUT)
    train, test = separer_train_test(docs)
    labels = sorted({d["theme"] for d in docs})
    print(f"{len(docs)} documents : train {len(train)} / test {len(test)} | thèmes : {labels}")

    os.makedirs(os.path.join(OUT_DIR, "tables"), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "figures"), exist_ok=True)
    table = lambda nom: os.path.join(OUT_DIR, "tables", f"{STUDENT_ID}_{REPRESENTATION}_{nom}")
    figure = lambda nom: os.path.join(OUT_DIR, "figures", f"{STUDENT_ID}_{REPRESENTATION}_{nom}")

    # ---------------- A. train / test ----------------
    print("\n=== A. Train / test ===")
    resultats, predictions, vocabulaire, modeles = entrainer_et_tester(train, test, labels)
    noms_modeles = [r["model"] for r in resultats]

    colonnes = ["representation", "model"] + METRIQUES + ["train_time_s", "predict_time_s",
                                                          "n_train", "n_test", "n_features", "seed", "student_id"]
    ecrire_csv(table("results.csv"), resultats, colonnes)
    with open(table("predictions.csv"), "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "y_true"] + noms_modeles)
        for i, d in enumerate(test):
            writer.writerow([d["id"], d["theme"]] + [predictions[nom][i] for nom in noms_modeles])
    with open(table("top_terms_svm.json"), "w", encoding="utf-8") as file:
        json.dump(termes_svm(modeles["SVM"], vocabulaire), file, ensure_ascii=False, indent=2)

    graphique_metriques(noms_modeles, metriques_pour_graphique(resultats), None,
                        f"TF-IDF, train/test ({len(test)} livres de test, {len(vocabulaire)} termes)",
                        figure("comparison_metrics.png"))
    graphique_confusions({r["model"]: r["confusion"] for r in resultats}, labels, figure("confusion_matrices.png"))

    # ---------------- B. validation croisée ----------------
    if VALIDATION_CROISEE:
        print(f"\n=== B. Validation croisée ({N_PLIS} plis) ===")
        lignes, resume, matrices = validation_croisee(docs, labels)
        ecrire_csv(table("cv_folds.csv"), lignes, ["model", "fold"] + METRIQUES)
        colonnes_cv = ["model", "representation", "student_id", "cv_folds"] + \
                      [m + s for m in METRIQUES for s in ("_mean", "_std")]
        ecrire_csv(table("results_cv.csv"), resume, colonnes_cv)
        graphique_metriques(noms_modeles, metriques_pour_graphique(resume, "_mean"),
                            metriques_pour_graphique(resume, "_std"),
                            f"TF-IDF, validation croisée {N_PLIS} plis (moyenne ± écart-type)",
                            figure("comparison_metrics_cv.png"))
        graphique_confusions(matrices, labels, figure("confusion_matrices_cv.png"))
        print("\nValidation croisée (accuracy et F1 macro, moyenne ± écart-type) :")
        for r in resume:
            print(f"{r['model']:<20} accuracy={r['accuracy_mean']:.3f} ± {r['accuracy_std']:.3f}   "
                  f"F1 macro={r['f1_macro_mean']:.3f} ± {r['f1_macro_std']:.3f}")

    print(f"\nRésultats dans {OUT_DIR}/")


if __name__ == "__main__":
    main()
