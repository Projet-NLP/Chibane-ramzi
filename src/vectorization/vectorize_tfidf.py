<<<<<<< HEAD
"""
TF-IDF écrit à la main.

    TF(t, d)     = n(t,d) / n(d)
    IDF(t)       = log(N / (n(t) + 1))
    TF-IDF(t, d) = TF(t, d) * IDF(t)

n(t,d) : occurrences de t dans d, n(d) : nombre de mots de d,
N : nombre de documents, n(t) : nombre de documents qui contiennent t.
Le vocabulaire et l'IDF sont calculés sur le train seulement.
Option NORMALISER : chaque vecteur est divisé par sa norme (pas dans la formule de base).

Entrée : data/processed/student_2_preprocessed.jsonl
Sortie : data/processed/tfidf/
"""
=======

>>>>>>> 96a20d5a68ef1d6c2e9c21a1b3f48f9e8e1e62da
import json
import math
import os
from collections import Counter

import numpy as np

# paramètres
INPUT = "data/processed/student_2_preprocessed.jsonl"
OUT_DIR = "data/processed/tfidf"
MIN_DF = 2        # mots présents dans au moins 2 documents du train
MAX_DF = 0.9      # ... et dans au plus 90 % des documents (l'IDF reste positif)
TOP_K = 15        # termes affichés par thème
EXEMPLE = True    # affiche un petit exemple calculé à la main
NORMALISER = True   # divise chaque vecteur par sa norme (voir README) ; False = TF-IDF de base seul


def charger_corpus(path):
    docs = []
    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                doc = json.loads(line)
                if doc["status"] == "ok":
                    docs.append(doc)
    return docs


def separer_train_test(docs):
    train = [d for d in docs if d["split"] == "train"]
    test = [d for d in docs if d["split"] == "test"]
    return train, test


# vocabulaire, TF, IDF
def doc_frequency(corpus):
    df = Counter()
    for doc in corpus:
        for mot in set(doc):
            df[mot] += 1
    return df


def construire_vocabulaire(corpus, min_df=MIN_DF, max_df=MAX_DF):
    # dictionnaire mot -> index, par ordre alphabétique
    df = doc_frequency(corpus)
    N = len(corpus)
    mots = [m for m in df if df[m] >= min_df and df[m] <= max_df * N]
    vocabulaire = {mot: i for i, mot in enumerate(sorted(mots))}
    return vocabulaire, df


def calcul_tf(doc):
    compte = Counter(doc)
    nd = len(doc)
    return {mot: n / nd for mot, n in compte.items()}


def calcul_idf(vocabulaire, df, N):
    return {mot: math.log(N / (df[mot] + 1)) for mot in vocabulaire}


def tfidf_vecteur(doc, vocabulaire, idf):
    tf = calcul_tf(doc)
    vecteur = [0.0] * len(vocabulaire)
    for mot, valeur in tf.items():
        if mot in vocabulaire:                      # mot inconnu du train : ignoré
            vecteur[vocabulaire[mot]] = valeur * idf[mot]
    return vecteur


def tfidf_corpus(corpus, vocabulaire, idf):
    return [tfidf_vecteur(doc, vocabulaire, idf) for doc in corpus]


def normaliser_vecteur(vecteur):
    # ||A|| = racine(somme des Ai^2)
    norme = math.sqrt(sum(a * a for a in vecteur))
    if norme == 0:
        return vecteur
    return [a / norme for a in vecteur]


def vectoriser(tokens_train, tokens_test):
    # vocabulaire et IDF calculés sur le train seulement
    vocabulaire, df = construire_vocabulaire(tokens_train)
    idf = calcul_idf(vocabulaire, df, len(tokens_train))
    X_train = tfidf_corpus(tokens_train, vocabulaire, idf)
    X_test = tfidf_corpus(tokens_test, vocabulaire, idf)
    if NORMALISER:
        X_train = [normaliser_vecteur(v) for v in X_train]
        X_test = [normaliser_vecteur(v) for v in X_test]
    return X_train, X_test, vocabulaire, idf


# similarité cosinus
def similarite_cosinus(vecteur1, vecteur2):
    produit = sum(a * b for a, b in zip(vecteur1, vecteur2))
    norme1 = math.sqrt(sum(a * a for a in vecteur1))
    norme2 = math.sqrt(sum(b * b for b in vecteur2))
    if norme1 == 0 or norme2 == 0:
        return 0.0
    return produit / (norme1 * norme2)


# termes les plus représentatifs de chaque thème
def termes_par_theme(X, themes, vocabulaire, k=TOP_K):
    mots = sorted(vocabulaire, key=vocabulaire.get)
    resultat = {}
    for theme in sorted(set(themes)):
        lignes = [x for x, t in zip(X, themes) if t == theme]
        moyenne = [sum(colonne) / len(lignes) for colonne in zip(*lignes)]
        meilleurs = sorted(range(len(mots)), key=lambda j: moyenne[j], reverse=True)[:k]
        resultat[theme] = [(mots[j], round(moyenne[j], 5)) for j in meilleurs]
    return resultat


# petit exemple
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
