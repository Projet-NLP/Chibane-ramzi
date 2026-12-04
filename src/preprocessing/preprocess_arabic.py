"""
Prétraitement des textes arabes.

Entrée : data/raw/student_2_books.jsonl
Sortie : data/processed/student_2_preprocessed.jsonl (un livre par ligne)
Le découpage train/test est fait ici, par livre.
"""
import json
import random
import re
from collections import Counter
from pathlib import Path

import nltk

INPUT = "data/raw/student_2_books.jsonl"
OUTPUT = "data/processed/student_2_preprocessed.jsonl"

NORMALISER_TA_MARBUTA = False   # ة -> ه
NORMALISER_HAMZA = True         # ؤ ئ -> ا (comme dans l'article)
RETIRER_STOPWORDS = True
UTILISER_STEMMING = False       # ISRIStemmer de NLTK (absent de l'article)
MIN_LONGUEUR_TOKEN = 2          # on retire les lettres isolées
MIN_TOKENS = 100                # en dessous, le livre est marqué "too_short"
TEST_SIZE = 1 / 3                # un tiers des livres de chaque thème pour le test
SEED = 42

# nos stopwords (ceux de NLTK sont ajoutés plus bas)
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

# on garde seulement les lettres arabes
tokenizer = nltk.RegexpTokenizer(r"[ء-ي]+")
stemmer = nltk.stem.ISRIStemmer()


def nettoyer_texte(text):
    text = re.sub(r"[ؐ-ًؚ-ٰٟۖ-ۭ]", "", text)   # diacritiques
    text = text.replace("ـ", "")                                         # tatweel
    text = re.sub(r"[أإآٱ]", "ا", text)                                  # alef
    text = text.replace("ى", "ي")                                        # alef maqsura
    text = text.replace("ک", "ك").replace("ی", "ي").replace("ے", "ي")   # lettres persanes
    text = text.replace("ہ", "ه").replace("ھ", "ه")
    if NORMALISER_TA_MARBUTA:
        text = text.replace("ة", "ه")
    if NORMALISER_HAMZA:
        text = text.replace("ؤ", "ا").replace("ئ", "ا")
    return text


def charger_stopwords():
    if not RETIRER_STOPWORDS:
        return set()
    nltk.download("stopwords", quiet=True)
    stopwords = set()
    for mot in set(BASE_STOPWORDS) | set(nltk.corpus.stopwords.words("arabic")):
        # les stopwords sont nettoyés comme le texte
        stopwords.update(tokenizer.tokenize(nettoyer_texte(mot)))
    return stopwords


def preprocess(text, stopwords):
    tokens = tokenizer.tokenize(nettoyer_texte(text))
    tokens = [t for t in tokens if len(t) >= MIN_LONGUEUR_TOKEN]
    tokens = [t for t in tokens if t not in stopwords]
    if UTILISER_STEMMING:
        tokens = [stemmer.stem(t) for t in tokens]
    return tokens


def decouper_train_test(livres):
    # un tiers des livres de chaque thème va dans le test
    ids_par_theme = {}
    for livre in livres:
        ids_par_theme.setdefault(livre["theme"], []).append(livre["id"])
    hasard = random.Random(SEED)
    split = {}
    for ids in ids_par_theme.values():
        ids.sort()
        hasard.shuffle(ids)
        n_test = max(1, round(len(ids) * TEST_SIZE))
        for i, id_livre in enumerate(ids):
            split[id_livre] = "test" if i < n_test else "train"
    return split


def main():
    with open(INPUT, encoding="utf-8") as f:
        livres = [json.loads(ligne) for ligne in f if ligne.strip()]
    split = decouper_train_test(livres)
    stopwords = charger_stopwords()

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

    Path(OUTPUT).parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT, "w", encoding="utf-8") as f:
        for resultat in resultats:
            f.write(json.dumps(resultat, ensure_ascii=False) + "\n")

    print(f"{len(resultats)} livres écrits dans {OUTPUT}")
    print("Statuts :", dict(Counter(r["status"] for r in resultats)))
    print("Thème / split :", dict(Counter((r["theme"], r["split"]) for r in resultats)))


if __name__ == "__main__":
    main()
