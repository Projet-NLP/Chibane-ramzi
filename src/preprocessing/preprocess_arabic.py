"""
Prétraitement commun des textes arabes (les 4 étudiants utilisent ce même script).

Usage, depuis la racine du projet :
    python -m src.preprocessing.preprocess_arabic                          # tous les data/raw/*.jsonl
    python -m src.preprocessing.preprocess_arabic data/raw/student_2_books.jsonl

Entrée : data/raw/student_N_books.jsonl  (un livre par ligne : id, theme, text, ...)
Sortie : data/processed/student_N_preprocessed.jsonl

Le prétraitement suit l'article (lettres arabes seulement, sans diacritiques, alef et hamza
normalisés, stopwords retirés). Le découpage train/test (2/3 - 1/3) se fait par livre et par thème,
et ne dépend que de l'id des livres du thème : il est le même pour tout le monde.
"""
import glob
import json
import os
import random
import re
import sys
from collections import Counter

import nltk

MIN_LONGUEUR_TOKEN = 2   # on retire les lettres isolées
MIN_TOKENS = 100         # en dessous, le livre est marqué "too_short"
TEST_SIZE = 1 / 3        # un tiers des livres de chaque thème pour le test
SEED = 42

# stopwords : liste GitHub (mohataher/arabic-stop-words, copiée dans stopwords_ar.txt) + celle de NLTK
STOPWORDS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stopwords_ar.txt")

# on garde seulement les lettres arabes
tokenizer = nltk.RegexpTokenizer(r"[\u0621-\u064A]+")


def nettoyer_texte(text):
    text = re.sub(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]", "", text)   # diacritiques
    text = text.replace("\u0640", "")                                  # tatweel
    text = re.sub(r"[أإآٱؤئ]", "ا", text)                              # alef et hamza -> alef (article)
    text = text.replace("ى", "ي")                                       # alef maqsura
    text = text.replace("ک", "ك").replace("ی", "ي").replace("ے", "ي")   # lettres persanes
    text = text.replace("ہ", "ه").replace("ھ", "ه")
    return text


def charger_stopwords():
    with open(STOPWORDS_FILE, encoding="utf-8-sig") as f:
        liste_github = f.read().split()
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords", quiet=True)

    stopwords = set()
    for mot in set(liste_github) | set(nltk.corpus.stopwords.words("arabic")):
        # les stopwords sont nettoyés comme le texte
        stopwords.update(tokenizer.tokenize(nettoyer_texte(mot)))
    return stopwords


def preprocess(text, stopwords):
    tokens = tokenizer.tokenize(nettoyer_texte(text))
    tokens = [t for t in tokens if len(t) >= MIN_LONGUEUR_TOKEN]
    return [t for t in tokens if t not in stopwords]


def decouper_train_test(livres):
    # un tiers des livres de chaque thème va dans le test
    ids_par_theme = {}
    for livre in livres:
        ids_par_theme.setdefault(livre["theme"], []).append(livre["id"])
    split = {}
    for theme, ids in ids_par_theme.items():
        ids.sort()
        random.Random(SEED).shuffle(ids)   # un mélange par thème : il ne dépend pas des autres thèmes
        n_test = max(1, round(len(ids) * TEST_SIZE))
        for i, id_livre in enumerate(ids):
            split[id_livre] = "test" if i < n_test else "train"
    return split


def traiter_fichier(entree, stopwords):
    # data/raw/student_2_books.jsonl -> data/processed/student_2_preprocessed.jsonl
    nom = os.path.basename(entree).replace("_books.jsonl", "").replace(".jsonl", "")
    sortie = os.path.join("data", "processed", nom + "_preprocessed.jsonl")

    with open(entree, encoding="utf-8") as f:
        livres = [json.loads(ligne) for ligne in f if ligne.strip()]
    split = decouper_train_test(livres)

    resultats = []
    for livre in livres:
        tokens = preprocess(livre.get("text", ""), stopwords)
        if len(tokens) == 0:
            status = "empty"
        elif len(tokens) < MIN_TOKENS:
            status = "too_short"
        else:
            status = "ok"
        resultat = dict(livre)
        resultat.pop("text", None)
        resultat.update({"split": split[livre["id"]], "text_clean": " ".join(tokens), "tokens": tokens,
                         "n_tokens": len(tokens), "status": status})
        resultats.append(resultat)

    os.makedirs(os.path.dirname(sortie), exist_ok=True)
    with open(sortie, "w", encoding="utf-8") as f:
        for resultat in resultats:
            f.write(json.dumps(resultat, ensure_ascii=False) + "\n")

    print(f"{entree} : {len(resultats)} livres écrits dans {sortie}")
    print("  Statuts :", dict(Counter(r["status"] for r in resultats)))
    print("  Thème / split :", dict(Counter((r["theme"], r["split"]) for r in resultats)))


def main():
    fichiers = sys.argv[1:] or sorted(glob.glob("data/raw/*.jsonl"))
    if not fichiers:
        sys.exit("Aucun fichier trouvé dans data/raw/")
    stopwords = charger_stopwords()
    for fichier in fichiers:
        traiter_fichier(fichier, stopwords)


if __name__ == "__main__":
    main()
