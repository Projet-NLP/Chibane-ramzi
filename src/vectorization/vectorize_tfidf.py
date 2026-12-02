"""
vectorize_tfidf.py : représentation TF-IDF écrite à la main.

Formules du TP7 :
    TF(t, d)     = n(t,d) / n(d)          n(t,d) : occurrences de t dans d ; n(d) : nombre de termes de d
    IDF(t)       = log( N / (n(t) + 1) )  N : nombre de documents ; n(t) : nombre de documents contenant t
    TF-IDF(t, d) = TF(t, d) * IDF(t)
    cosinus(A, B) = (A . B) / (||A|| * ||B||)
Option NORMALISER : chaque vecteur TF-IDF est divisé par sa norme ||A|| (pas dans la formule du TP7).

Le vocabulaire et l'IDF sont calculés sur le TRAIN uniquement (TP6 : on ne teste pas sur les données
d'entraînement). Le test utilise le vocabulaire et l'IDF du train ; les mots inconnus sont ignorés.

Entrée : data/processed/student_2_preprocessed.jsonl (colonnes tokens, theme, split, status)
Sortie : data/processed/tfidf/ : vocabulary.json, idf.json, X_train.npy, X_test.npy, documents.json
"""
import json
import math
import os
from collections import Counter

import numpy as np

# ---------------------------------------------------------------------
# Paramètres (à modifier ici)
# ---------------------------------------------------------------------
INPUT = "data/processed/student_2_preprocessed.jsonl"
OUT_DIR = "data/processed/tfidf"
MIN_DF = 2        # on garde les mots présents dans au moins 2 documents du train
MAX_DF = 0.9      # ... et dans au plus 90 % des documents du train (IDF toujours > 0)
TOP_K = 15        # nombre de termes affichés par thème
EXEMPLE = True    # affiche un petit exemple calculé à la main (comme au TP7)
NORMALISER = True   # divise chaque vecteur TF-IDF par sa norme ||A|| (celle du cosinus du TP7).
                    # Étape ajoutée à la formule du TP7 : sans elle, SVM et régression logistique
                    # classent mal (voir README). Mettre False pour avoir le TF-IDF du TP7 seul.


# ---------------------------------------------------------------------
# 1) Chargement
# ---------------------------------------------------------------------
def charger_corpus(path):
    """Lit le fichier .jsonl et garde les documents au statut 'ok'."""
    docs = []
    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                doc = json.loads(line)
                if doc["status"] == "ok":
                    docs.append(doc)
    return docs


def separer_train_test(docs):
    """Utilise la colonne `split` créée au prétraitement."""
    train = [d for d in docs if d["split"] == "train"]
    test = [d for d in docs if d["split"] == "test"]
    return train, test


# ---------------------------------------------------------------------
# 2) Vocabulaire, TF, IDF (TP7)
# ---------------------------------------------------------------------
def doc_frequency(corpus):
    """Pour chaque mot : nombre de documents qui le contiennent (n(t))."""
    df = Counter()
    for doc in corpus:
        for mot in set(doc):
            df[mot] += 1
    return df


def construire_vocabulaire(corpus, min_df=MIN_DF, max_df=MAX_DF):
    """Dictionnaire mot -> index, par ordre alphabétique. Retourne aussi df."""
    df = doc_frequency(corpus)
    N = len(corpus)
    mots = [m for m in df if df[m] >= min_df and df[m] <= max_df * N]
    vocabulaire = {mot: i for i, mot in enumerate(sorted(mots))}
    return vocabulaire, df


def calcul_tf(doc):
    """TF(t, d) = n(t,d) / n(d) pour chaque mot du document."""
    compte = Counter(doc)
    nd = len(doc)
    return {mot: n / nd for mot, n in compte.items()}


def calcul_idf(vocabulaire, df, N):
    """IDF(t) = log(N / (n(t) + 1))."""
    return {mot: math.log(N / (df[mot] + 1)) for mot in vocabulaire}


def tfidf_vecteur(doc, vocabulaire, idf):
    """Vecteur TF-IDF d'un document (liste de la taille du vocabulaire)."""
    tf = calcul_tf(doc)
    vecteur = [0.0] * len(vocabulaire)
    for mot, valeur in tf.items():
        if mot in vocabulaire:                      # mot inconnu du train : ignoré
            vecteur[vocabulaire[mot]] = valeur * idf[mot]
    return vecteur


def tfidf_corpus(corpus, vocabulaire, idf):
    """Matrice TF-IDF : une ligne par document."""
    return [tfidf_vecteur(doc, vocabulaire, idf) for doc in corpus]


def normaliser_vecteur(vecteur):
    """Divise le vecteur par sa norme ||A|| = racine(somme des Ai^2) (comme dans le cosinus du TP7)."""
    norme = math.sqrt(sum(a * a for a in vecteur))
    if norme == 0:
        return vecteur
    return [a / norme for a in vecteur]


def vectoriser(tokens_train, tokens_test):
    """Vocabulaire et IDF appris sur le train seulement. Retourne X_train, X_test, vocabulaire, idf."""
    vocabulaire, df = construire_vocabulaire(tokens_train)
    idf = calcul_idf(vocabulaire, df, len(tokens_train))
    X_train = tfidf_corpus(tokens_train, vocabulaire, idf)
    X_test = tfidf_corpus(tokens_test, vocabulaire, idf)
    if NORMALISER:
        X_train = [normaliser_vecteur(v) for v in X_train]
        X_test = [normaliser_vecteur(v) for v in X_test]
    return X_train, X_test, vocabulaire, idf


# ---------------------------------------------------------------------
# 3) Similarité cosinus (TP7)
# ---------------------------------------------------------------------
def similarite_cosinus(vecteur1, vecteur2):
    produit = sum(a * b for a, b in zip(vecteur1, vecteur2))
    norme1 = math.sqrt(sum(a * a for a in vecteur1))
    norme2 = math.sqrt(sum(b * b for b in vecteur2))
    if norme1 == 0 or norme2 == 0:
        return 0.0
    return produit / (norme1 * norme2)


# ---------------------------------------------------------------------
# 4) Termes les plus représentatifs d'un thème (contrôle visuel)
# ---------------------------------------------------------------------
def termes_par_theme(X, themes, vocabulaire, k=TOP_K):
    """Les k mots au plus fort TF-IDF moyen pour chaque thème (calculé sur le train)."""
    mots = sorted(vocabulaire, key=vocabulaire.get)
    resultat = {}
    for theme in sorted(set(themes)):
        lignes = [x for x, t in zip(X, themes) if t == theme]
        moyenne = [sum(colonne) / len(lignes) for colonne in zip(*lignes)]
        meilleurs = sorted(range(len(mots)), key=lambda j: moyenne[j], reverse=True)[:k]
        resultat[theme] = [(mots[j], round(moyenne[j], 5)) for j in meilleurs]
    return resultat


# ---------------------------------------------------------------------
# 5) Petit exemple à la main (comme au TP7)
# ---------------------------------------------------------------------
def exemple():
    corpus = [["كتاب", "تاريخ", "مصر"], ["كتاب", "فلسفة", "عقل", "عقل"],
              ["تاريخ", "مصر", "نيل"], ["فلسفة", "عقل", "منطق"]]
    vocabulaire, df = construire_vocabulaire(corpus, min_df=1, max_df=1.0)
    idf = calcul_idf(vocabulaire, df, len(corpus))
    X = tfidf_corpus(corpus, vocabulaire, idf)
    print("\n=== Exemple : 4 documents ===")
    print("Vocabulaire :", vocabulaire)
    print("IDF         :", {m: round(v, 4) for m, v in idf.items()})
    for i, ligne in enumerate(X):
        print(f"doc {i} :", [round(v, 4) for v in ligne])
    print("cosinus(doc 0, doc 2) =", round(similarite_cosinus(X[0], X[2]), 4))
    print("cosinus(doc 0, doc 1) =", round(similarite_cosinus(X[0], X[1]), 4))


# ---------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------
def main():
    docs = charger_corpus(INPUT)
    train, test = separer_train_test(docs)
    print(f"{len(docs)} documents : train {len(train)} / test {len(test)}")

    X_train, X_test, vocabulaire, idf = vectoriser([d["tokens"] for d in train], [d["tokens"] for d in test])
    print(f"Vocabulaire (appris sur le train) : {len(vocabulaire)} termes")
    print(f"X_train : {len(X_train)} x {len(vocabulaire)} | X_test : {len(X_test)} x {len(vocabulaire)}")

    print("\n=== Termes les plus représentatifs par thème (TF-IDF moyen, train) ===")
    for theme, termes in termes_par_theme(X_train, [d["theme"] for d in train], vocabulaire).items():
        print(f"[{theme}] " + " | ".join(f"{mot} ({score})" for mot, score in termes))

    if EXEMPLE:
        exemple()

    os.makedirs(OUT_DIR, exist_ok=True)
    np.save(os.path.join(OUT_DIR, "X_train.npy"), np.array(X_train))
    np.save(os.path.join(OUT_DIR, "X_test.npy"), np.array(X_test))
    with open(os.path.join(OUT_DIR, "vocabulary.json"), "w", encoding="utf-8") as file:
        json.dump(sorted(vocabulaire, key=vocabulaire.get), file, ensure_ascii=False)
    with open(os.path.join(OUT_DIR, "idf.json"), "w", encoding="utf-8") as file:
        json.dump(idf, file, ensure_ascii=False)
    with open(os.path.join(OUT_DIR, "documents.json"), "w", encoding="utf-8") as file:
        json.dump({"train": [{"id": d["id"], "theme": d["theme"]} for d in train],
                   "test": [{"id": d["id"], "theme": d["theme"]} for d in test]}, file, ensure_ascii=False)
    print(f"\nFichiers écrits dans {OUT_DIR}/")


if __name__ == "__main__":
    main()
