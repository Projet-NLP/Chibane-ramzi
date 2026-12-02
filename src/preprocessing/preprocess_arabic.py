"""
preprocess_arabic.py : prétraitement des textes arabes.

Méthodes des TP :
  TP1 : re.sub pour le nettoyage
  TP2 : RegexpTokenizer, stopwords NLTK (liste en compréhension), stemming
  TP6 : découpage train/test par tranches de liste

Entrée : data/raw/student_2_books.jsonl
Sortie : data/processed/student_2_preprocessed.jsonl (1 livre par ligne), avec les champs d'origine
         (sans le texte brut) + text_clean, tokens, n_tokens, status, split

Le découpage train/test est fait ici, une seule fois, par livre et par thème.
"""
import json
import os
import random
import re
from collections import Counter

import nltk

# ---------------------------------------------------------------------
# Paramètres (à modifier ici)
# ---------------------------------------------------------------------
INPUT = "data/raw/student_2_books.jsonl"
OUTPUT = "data/processed/student_2_preprocessed.jsonl"

NORMALISER_TA_MARBUTA = False   # ة -> ه
NORMALISER_HAMZA = False        # ؤ -> و, ئ -> ي
RETIRER_STOPWORDS = True
UTILISER_STEMMING = True        # ISRIStemmer de NLTK
MIN_LONGUEUR_TOKEN = 2          # on retire les lettres isolées
MIN_TOKENS = 100                # en dessous, le livre est marqué "too_short"
TEST_SIZE = 0.2
SEED = 42

# Mots vides arabes (notre liste ; on y ajoute celle de NLTK)
BASE_STOPWORDS = """
من في على الى إلى عن مع هذا هذه هذان هاتان ذلك تلك هؤلاء أولئك اولئك هنا هناك هنالك
الذي التي الذين اللذان اللتان اللاتي اللائي ما ماذا متى أين اين كيف لماذا هل
أن ان إن أنّ إنّ إنه إنها أنه أنها أنهم إنهم كان كانت كانوا كنت كنا يكون تكون يكن تكن
لم لن لا ليس ليست ليسوا قد لقد ثم أو او أم بل لكن لكنّ لكنه لكنها
إذا اذا إذ اذ حتى بعد قبل بين عند عندما حيث كل بعض أي اي غير سوى دون خلال منذ مثل نحو
فوق تحت أمام وراء حول عليه عليها عليهم عليهما إليه إليها إليهم منه منها منهم فيه فيها فيهم
به بها بهم له لها لهم لهما هو هي هم هن هما أنت انا أنا نحن أنتم أنتن
كما كذلك لذلك هكذا الآن الان اليوم أيضا ايضا فقط جدا كثير كثيرا قليل
ربما لعل ليت كلا كلتا أحد احد إحدى احدى نفس ذات ذو ذوو عدة
يا أيها أيتها إلا الا إنما انما أما اما لو لولا سوف كي لكي
قال قالت يقول وقد وهو وهي وكان وفي ومن وعلى والى وإلى وأن وان وما ولا ولم ولن وقال
فقد فهو فهي فكان فإن فان فما فلا فلم
عن عنه عنها عنهم منذ لدى لدي لديه لديها ضد عبر بدون
""".split()


# ---------------------------------------------------------------------
# 1) Nettoyage du texte (re.sub, comme au TP1)
# ---------------------------------------------------------------------
def nettoyer_texte(text):
    """Normalise le texte arabe. Le texte est ensuite découpé en tokens avec RegexpTokenizer."""
    text = re.sub(r"[ؐ-ًؚ-ٰٟۖ-ۭ]", "", text)   # diacritiques (tashkeel)
    text = text.replace("ـ", "")                                                  # tatweel
    text = re.sub(r"[أإآٱ]", "ا", text)                                           # alef
    text = text.replace("ى", "ي")                                                 # alef maqsura
    text = text.replace("ک", "ك").replace("ی", "ي").replace("ے", "ي")            # lettres persanes / urdu
    text = text.replace("ہ", "ه").replace("ھ", "ه")
    if NORMALISER_TA_MARBUTA:
        text = text.replace("ة", "ه")
    if NORMALISER_HAMZA:
        text = text.replace("ؤ", "و").replace("ئ", "ي")
    return text


# Tokenisation : on ne garde que les lettres arabes (TP2, nltk.RegexpTokenizer)
tokenizer = nltk.RegexpTokenizer(r"[ء-ي]+")


def construire_stopwords():
    """Notre liste + stopwords.words('arabic') de NLTK, nettoyées comme le texte."""
    nltk.download("stopwords", quiet=True)
    mots = set(BASE_STOPWORDS) | set(nltk.corpus.stopwords.words("arabic"))
    stopwords = set()
    for mot in mots:
        stopwords.update(tokenizer.tokenize(nettoyer_texte(mot)))
    return stopwords


stopwords = construire_stopwords() if RETIRER_STOPWORDS else set()
isri = nltk.stem.ISRIStemmer()


# ---------------------------------------------------------------------
# 2) Prétraitement d'un document (même idée que preprocess(doc) du TP7)
# ---------------------------------------------------------------------
def preprocess(doc):
    """Texte brut -> liste de tokens."""
    doc = nettoyer_texte(doc)
    tokens = tokenizer.tokenize(doc)
    tokens = [t for t in tokens if len(t) >= MIN_LONGUEUR_TOKEN]
    tokens = [t for t in tokens if t not in stopwords]
    if UTILISER_STEMMING:
        tokens = [isri.stem(t) for t in tokens]
    return tokens


# ---------------------------------------------------------------------
# 3) Découpage train/test par livre et par thème (tranches de liste, TP6)
# ---------------------------------------------------------------------
def decouper_train_test(livres):
    """Retourne {id_livre: "train" ou "test"}. 20 % de chaque thème en test (au moins 1)."""
    par_theme = {}
    for livre in livres:
        par_theme.setdefault(livre["theme"], []).append(livre["id"])
    hasard = random.Random(SEED)
    split = {}
    for theme, ids in par_theme.items():
        ids = sorted(ids)
        hasard.shuffle(ids)
        n_test = max(1, round(len(ids) * TEST_SIZE))
        for id_livre in ids[:n_test]:
            split[id_livre] = "test"
        for id_livre in ids[n_test:]:
            split[id_livre] = "train"
    return split


# ---------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------
def main():
    livres = []
    with open(INPUT, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                livres.append(json.loads(line))
    split = decouper_train_test(livres)

    resultats = []
    for livre in livres:
        tokens = preprocess(livre.get("text", ""))
        if len(tokens) == 0:
            status = "empty"
        elif len(tokens) < MIN_TOKENS:
            status = "too_short"
        else:
            status = "ok"
        ligne = {cle: valeur for cle, valeur in livre.items() if cle != "text"}
        ligne.update({"split": split[livre["id"]], "text_clean": " ".join(tokens), "tokens": tokens,
                      "n_tokens": len(tokens), "status": status})
        resultats.append(ligne)

    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    with open(OUTPUT, "w", encoding="utf-8") as file:
        for ligne in resultats:
            file.write(json.dumps(ligne, ensure_ascii=False) + "\n")

    print(f"{len(resultats)} livres écrits dans {OUTPUT}")
    print("Statuts :", dict(Counter(r["status"] for r in resultats)))
    print("Thème / split :", dict(Counter((r["theme"], r["split"]) for r in resultats)))
    frequents = Counter(t for r in resultats if r["split"] == "train" for t in r["tokens"]).most_common(10)
    print("10 tokens les plus fréquents (train) :", [mot for mot, _ in frequents])


if __name__ == "__main__":
    main()
