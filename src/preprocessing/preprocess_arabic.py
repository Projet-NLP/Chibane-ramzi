#!/usr/bin/env python3
"""
preprocess_arabic.py : prétraitement des textes arabes du Bloc 1 (Étudiant 2).

Entrée  : data/raw/student_2_books.jsonl   (id, title, author, theme, url, text, student_id, ...)
Sortie  : data/processed/student_2_preprocessed.jsonl  (1 document par ligne), avec :
          text_raw (brut), text_clean, tokens, n_tokens, status, split
          + tous les champs d'origine (id, title, author, theme, url, student_id) => traçabilité.

Principe anti-fuite de données (data leakage) :
  * Toutes les étapes ci-dessous sont SANS ÉTAT : chaque document est traité seul, aucune
    statistique du corpus n'est calculée ici (pas de vocabulaire, pas d'IDF).
  * Le découpage train/test est fait ICI, une seule fois, PAR LIVRE et stratifié par thème,
    avec une graine fixe. Tout le monde du groupe réutilise la colonne `split`.
  * Plus tard : TfidfVectorizer.fit() uniquement sur split == "train", puis .transform() sur "test".
  * Option --chunk-size : un livre est coupé en morceaux ; chaque morceau hérite du split de son
    livre (sinon des morceaux d'un même livre seraient en train ET en test = fuite).

Usage :
  python -m src.preprocessing.preprocess_arabic
  python -m src.preprocessing.preprocess_arabic --normalize-ta-marbuta --min-tokens 200
  python -m src.preprocessing.preprocess_arabic --chunk-size 1000          # plus d'exemples d'entraînement
"""
import argparse
import json
import random
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Set

# ---------------------------------------------------------------------
# Configuration : chaque étape est activable / désactivable
# ---------------------------------------------------------------------
@dataclass
class PreprocessConfig:
    unicode_normalize: bool = True      # NFKC : ramène les formes de présentation (ﻫ, ﻻ...) aux lettres de base
    remove_diacritics: bool = True      # supprime tashkeel / harakat
    remove_tatweel: bool = True         # supprime ـ
    normalize_alef: bool = True         # أ إ آ ٱ -> ا
    normalize_alef_maqsura: bool = True  # ى -> ي
    normalize_ta_marbuta: bool = False  # ة -> ه (option dédiée : peut fusionner des mots différents)
    normalize_hamza: bool = False       # ؤ -> و , ئ -> ي (option)
    normalize_persian: bool = True      # ک -> ك , ی -> ي ... (lettres persanes/urdu rencontrées dans les livres)
    keep_only_arabic: bool = True       # ne garde que les lettres arabes + espaces (retire chiffres, ponctuation, latin)
    remove_digits: bool = True          # (si keep_only_arabic=False) retire les chiffres arabes/latins
    remove_punctuation: bool = True     # (si keep_only_arabic=False) retire la ponctuation arabe et latine
    remove_stopwords: bool = True
    use_nltk_stopwords: bool = False    # ajoute stopwords.words("arabic") si nltk + données disponibles
    custom_stopwords: List[str] = field(default_factory=list)  # mots à ajouter
    min_token_len: int = 2              # retire les tokens plus courts (lettres isolées)
    min_tokens: int = 100               # en dessous : document signalé "too_short"


# ---------------------------------------------------------------------
# Étapes de nettoyage (fonctions indépendantes, sans état)
# ---------------------------------------------------------------------
# Tashkeel : fathatan..sukun, signe alef suscrit, marques coraniques (U+0610-061A, U+064B-065F, U+0670, U+06D6-06ED)
_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
_TATWEEL = "ـ"
_NON_ARABIC = re.compile(r"[^ء-ي\s]")   # tout sauf lettres arabes de base et espaces
_DIGITS = re.compile(r"\d+")                     # \d couvre chiffres latins, arabes-indiques et persans
# Ponctuation : tout ce qui n'est ni lettre, ni chiffre, ni espace (couvre « » ، ؛ ؟ … " ( ) - etc.)
_PUNCT = re.compile(r"[^\w\s]|_", flags=re.UNICODE)
_SPACES = re.compile(r"\s+")


def clean_unicode(text: str) -> str:
    """NFKC : unifie les formes de présentation arabes (ex. ﻫ -> ه)."""
    return unicodedata.normalize("NFKC", text)


def remove_diacritics(text: str) -> str:
    """Supprime les voyelles brèves et signes (tashkeel)."""
    return _DIACRITICS.sub("", text)


def remove_tatweel(text: str) -> str:
    """Supprime l'allongement décoratif ـ."""
    return text.replace(_TATWEEL, "")


def normalize_arabic(text: str, cfg: PreprocessConfig) -> str:
    """Normalisation orthographique standard, lettre par lettre selon la config."""
    table = {}
    if cfg.normalize_alef:
        table.update({ord(c): "ا" for c in "أإآٱ"})
    if cfg.normalize_alef_maqsura:
        table[ord("ى")] = "ي"
    if cfg.normalize_ta_marbuta:
        table[ord("ة")] = "ه"
    if cfg.normalize_hamza:
        table[ord("ؤ")] = "و"
        table[ord("ئ")] = "ي"
    if cfg.normalize_persian:
        table.update({ord("ک"): "ك", ord("ی"): "ي", ord("ے"): "ي", ord("ہ"): "ه", ord("ھ"): "ه"})
    return text.translate(table)


def remove_noise(text: str, cfg: PreprocessConfig) -> str:
    """Retire chiffres / ponctuation / caractères non arabes, puis réduit les espaces."""
    if cfg.keep_only_arabic:
        text = _NON_ARABIC.sub(" ", text)
    else:
        if cfg.remove_digits:
            text = _DIGITS.sub(" ", text)
        if cfg.remove_punctuation:
            text = _PUNCT.sub(" ", text)
    return _SPACES.sub(" ", text).strip()   # espaces multiples et sauts de ligne parasites -> 1 espace


def clean_text(text: str, cfg: PreprocessConfig) -> str:
    """Enchaîne les étapes de nettoyage. Retourne le texte nettoyé (une seule chaîne)."""
    if cfg.unicode_normalize:
        text = clean_unicode(text)
    if cfg.remove_diacritics:
        text = remove_diacritics(text)
    if cfg.remove_tatweel:
        text = remove_tatweel(text)
    text = normalize_arabic(text, cfg)
    return remove_noise(text, cfg)


# ---------------------------------------------------------------------
# Stopwords + tokenisation
# ---------------------------------------------------------------------
# Liste compacte de mots outils arabes (écrits en orthographe standard ; elle est normalisée
# avec la MÊME config que le texte, pour que la comparaison reste cohérente).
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
هذه هذا ذلك التي الذي
""".split()


def build_stopwords(cfg: PreprocessConfig) -> Set[str]:
    """Construit l'ensemble de stopwords, normalisé comme le texte."""
    words = set(BASE_STOPWORDS) | set(cfg.custom_stopwords)
    if cfg.use_nltk_stopwords:
        try:
            from nltk.corpus import stopwords
            words |= set(stopwords.words("arabic"))
        except Exception as e:   # nltk absent ou données non téléchargées
            print(f"[avertissement] stopwords NLTK indisponibles ({e}) : liste interne seule.")
    # même nettoyage que les documents (diacritiques, alef, etc.)
    normalized = {clean_text(w, cfg) for w in words}
    normalized.discard("")
    return normalized


def tokenize(text_clean: str) -> List[str]:
    """Tokenisation simple : le texte nettoyé est déjà séparé par des espaces uniques."""
    return text_clean.split()


def filter_tokens(tokens: List[str], cfg: PreprocessConfig, stopwords: Set[str]) -> List[str]:
    """Retire les tokens trop courts et (option) les stopwords."""
    out = [t for t in tokens if len(t) >= cfg.min_token_len]
    if cfg.remove_stopwords:
        out = [t for t in out if t not in stopwords]
    return out


def preprocess_document(text: str, cfg: PreprocessConfig, stopwords: Set[str]) -> dict:
    """Texte brut -> {text_clean, tokens, n_tokens, status}. Sans état, donc sans fuite."""
    cleaned = clean_text(text or "", cfg)
    tokens = filter_tokens(tokenize(cleaned), cfg, stopwords)
    if not tokens:
        status = "empty"
    elif len(tokens) < cfg.min_tokens:
        status = "too_short"
    else:
        status = "ok"
    return {"text_clean": " ".join(tokens), "tokens": tokens, "n_tokens": len(tokens), "status": status}


# ---------------------------------------------------------------------
# Découpage train/test (par livre, stratifié par thème, reproductible)
# ---------------------------------------------------------------------
def stratified_split(records: List[dict], test_size: float, seed: int) -> dict:
    """Retourne {id_livre: "train"|"test"}. Au moins 1 livre test par thème (si ≥ 2 livres)."""
    by_theme = {}
    for r in records:
        by_theme.setdefault(r["theme"], []).append(r["id"])
    rng = random.Random(seed)
    split = {}
    for theme, ids in by_theme.items():
        ids = sorted(ids)               # ordre déterministe avant mélange
        rng.shuffle(ids)
        n_test = max(1, round(len(ids) * test_size)) if len(ids) >= 2 else 0
        for i, book_id in enumerate(ids):
            split[book_id] = "test" if i < n_test else "train"
    return split


def chunk_tokens(tokens: List[str], size: int) -> List[List[str]]:
    """Coupe une liste de tokens en morceaux consécutifs de `size` tokens."""
    return [tokens[i:i + size] for i in range(0, len(tokens), size)]


# ---------------------------------------------------------------------
# Entrées / sorties
# ---------------------------------------------------------------------
def read_jsonl(path: Path) -> List[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    print("[avertissement] ligne JSON illisible ignorée")
    return rows


def run(args) -> None:
    cfg = PreprocessConfig(
        normalize_ta_marbuta=args.normalize_ta_marbuta,
        normalize_hamza=args.normalize_hamza,
        remove_stopwords=not args.no_stopwords,
        use_nltk_stopwords=args.nltk_stopwords,
        min_tokens=args.min_tokens,
    )
    if args.custom_stopwords:
        cfg.custom_stopwords = Path(args.custom_stopwords).read_text(encoding="utf-8").split()
    stopwords = build_stopwords(cfg)

    records = read_jsonl(Path(args.input))
    if not records:
        raise SystemExit(f"Aucun document dans {args.input}")
    # un livre = un id ; on retire d'éventuels doublons (sécurité)
    seen, uniq = set(), []
    for r in records:
        if r["id"] not in seen:
            seen.add(r["id"])
            uniq.append(r)
    split = stratified_split(uniq, args.test_size, args.seed)

    out_rows = []
    for r in uniq:
        res = preprocess_document(r.get("text", ""), cfg, stopwords)
        base = {k: v for k, v in r.items() if k != "text"}   # traçabilité : on garde tous les champs d'origine
        base["split"] = split[r["id"]]
        if args.chunk_size > 0 and res["status"] != "empty":
            # morceaux : même split que le livre parent ; text_raw non dupliqué
            for i, part in enumerate(chunk_tokens(res["tokens"], args.chunk_size)):
                if len(part) < args.chunk_size // 2:     # dernier morceau trop court : ignoré
                    continue
                out_rows.append({**base, "id": f"{r['id']}_c{i}", "parent_id": r["id"], "text_raw": None,
                                 "text_clean": " ".join(part), "tokens": part, "n_tokens": len(part),
                                 "status": "ok"})
        else:
            out_rows.append({**base, "parent_id": r["id"], "text_raw": r.get("text", ""), **res})

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Rapport
    print(f"{len(uniq)} livres lus -> {len(out_rows)} documents écrits dans {out}")
    print("Statuts :", dict(Counter(r["status"] for r in out_rows)))
    print("Par thème/split :", dict(Counter((r["theme"], r["split"]) for r in out_rows)))
    bad = [r["id"] for r in out_rows if r["status"] != "ok"]
    if bad:
        print("À vérifier (vides ou trop courts) :", bad)
    top = Counter(t for r in out_rows if r["split"] == "train" for t in r["tokens"]).most_common(10)
    print("10 tokens les plus fréquents (train) :", [w for w, _ in top])


def main() -> None:
    ap = argparse.ArgumentParser(description="Prétraitement de textes arabes (Étudiant 2)")
    ap.add_argument("--input", default="data/raw/student_2_books.jsonl")
    ap.add_argument("--output", default="data/processed/student_2_preprocessed.jsonl")
    ap.add_argument("--normalize-ta-marbuta", action="store_true", help="ة -> ه")
    ap.add_argument("--normalize-hamza", action="store_true", help="ؤ -> و, ئ -> ي")
    ap.add_argument("--no-stopwords", action="store_true", help="ne pas retirer les stopwords")
    ap.add_argument("--nltk-stopwords", action="store_true", help="ajouter les stopwords NLTK arabes")
    ap.add_argument("--custom-stopwords", help="fichier texte (mots séparés par espaces/lignes)")
    ap.add_argument("--min-tokens", type=int, default=100, help="seuil 'too_short' (tokens)")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--chunk-size", type=int, default=0, help="0 = un document par livre")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
