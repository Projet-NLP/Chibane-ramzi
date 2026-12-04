"""
Entraînement et évaluation des 5 classifieurs sur le TF-IDF.

A. train / test, 2/3 - 1/3 (colonne split du prétraitement)
B. validation croisée à 5 plis, par livre (le TF-IDF est recalculé dans chaque pli)

Les métriques sont calculées pour la classe positive = le 2e thème par ordre alphabétique
(philosophie). Résultats dans results/tables/ et results/figures/
"""
import csv
import json
import math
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
N_PLIS = 5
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


def moyenne(valeurs):
    return sum(valeurs) / len(valeurs)


def ecart_type(valeurs):
    m = moyenne(valeurs)
    return math.sqrt(sum((v - m) ** 2 for v in valeurs) / (len(valeurs) - 1))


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
                      "confusion": matrice, "y_pred": y_pred, "modele": modele})
        resultats.append(ligne)
        print(f"{nom:<20} accuracy={ligne['accuracy']:.3f}  F1={ligne['f1']:.3f}  "
              f"train={temps_train:.2f}s  predict={temps_predict:.3f}s")
    return resultats, vocabulaire


def termes_svm(modele, vocabulaire, k=20):
    mots = sorted(vocabulaire, key=vocabulaire.get)
    coef = modele.coef_[0]          # positif -> classes_[1], négatif -> classes_[0]
    ordre = sorted(range(len(mots)), key=lambda j: coef[j])
    return {modele.classes_[0]: [mots[j] for j in ordre[:k]],
            modele.classes_[1]: [mots[j] for j in ordre[::-1][:k]]}


def faire_plis(docs, n_plis):
    # les livres de chaque thème sont mélangés puis répartis entre les plis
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
    lignes = []        # une ligne par modèle et par pli
    matrices = {}      # matrice de confusion cumulée sur les 5 plis
    for k in range(N_PLIS):
        test = plis[k]
        train = [d for i, pli in enumerate(plis) if i != k for d in pli]
        print(f"\n--- pli {k + 1}/{N_PLIS} : {len(train)} livres train, {len(test)} livres test ---")
        resultats, _ = entrainer_et_tester(train, test, labels)
        for r in resultats:
            lignes.append({"model": r["model"], "fold": k, **{m: r[m] for m in METRIQUES}})
            total = matrices.setdefault(r["model"], [[0, 0], [0, 0]])
            for a in range(2):
                for b in range(2):
                    total[a][b] += r["confusion"][a][b]

    resume = []
    for nom in matrices:
        ligne = {"model": nom, "representation": REPRESENTATION, "student_id": STUDENT_ID}
        for m in METRIQUES:
            valeurs = [l[m] for l in lignes if l["model"] == nom]
            ligne[m + "_mean"] = moyenne(valeurs)
            ligne[m + "_std"] = ecart_type(valeurs)
        resume.append(ligne)
    return lignes, resume, matrices


def graphique_metriques(noms_modeles, valeurs, erreurs, titre, fichier):
    # valeurs : {nom de la métrique: une valeur par modèle}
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


def donnees_graphique(lignes, suffixe=""):
    noms = {"Accuracy": "accuracy", "Precision": "precision", "Recall": "recall", "F1": "f1"}
    return {nom: [l[cle + suffixe] for l in lignes] for nom, cle in noms.items()}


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
    with open(table("top_terms_svm.json"), "w", encoding="utf-8") as f:
        json.dump(termes_svm(resultats[0]["modele"], vocabulaire), f, ensure_ascii=False, indent=2)

    graphique_metriques(noms_modeles, donnees_graphique(resultats), None,
                        f"TF-IDF, train/test ({len(test)} livres de test, {len(vocabulaire)} termes)",
                        figure("comparison_metrics.png"))
    graphique_confusions({r["model"]: r["confusion"] for r in resultats}, labels, figure("confusion_matrices.png"))

    # B. validation croisée
    print(f"\n=== B. Validation croisée ({N_PLIS} plis) ===")
    lignes, resume, matrices = validation_croisee(docs, labels)
    ecrire_csv(table("cv_folds.csv"), lignes, ["model", "fold"] + METRIQUES)
    colonnes_cv = ["model", "representation", "student_id"] + [m + s for m in METRIQUES for s in ("_mean", "_std")]
    ecrire_csv(table("results_cv.csv"), resume, colonnes_cv)
    graphique_metriques(noms_modeles, donnees_graphique(resume, "_mean"), donnees_graphique(resume, "_std"),
                        f"TF-IDF, validation croisée {N_PLIS} plis (moyenne ± écart-type)",
                        figure("comparison_metrics_cv.png"))
    graphique_confusions(matrices, labels, figure("confusion_matrices_cv.png"))

    print("\nValidation croisée (moyenne ± écart-type) :")
    for r in resume:
        print(f"{r['model']:<20} accuracy={r['accuracy_mean']:.3f} ± {r['accuracy_std']:.3f}   "
              f"F1={r['f1_mean']:.3f} ± {r['f1_std']:.3f}")
    print(f"\nRésultats dans {OUT_DIR}/")


if __name__ == "__main__":
    main()
