#!/usr/bin/env python3
"""
vectorize_tfidf.py : représentation TF-IDF des textes arabes prétraités (Étudiant 2, Bloc 3).

Entrée  : data/processed/student_2_preprocessed.jsonl (ou .csv) produit par preprocess_arabic.py
          colonnes utilisées : id, theme, text_clean, status, split (+ parent_id si découpé en morceaux)
Sortie  : data/processed/tfidf/ -> X_train.npz, X_test.npz, y_train.npy, y_test.npy, ids_*.json,
          vectorizer.joblib, vocabulary.json   (rechargeables par le Bloc 4 avec load_artifacts())

Anti-fuite de données (data leakage) :
  1. Le découpage train/test est décidé AVANT toute vectorisation (colonne `split` du Bloc 2,
     par livre et stratifié par thème ; sinon découpage de secours reproductible, aussi par livre).
  2. Le vocabulaire ET les IDF sont appris par `fit` sur le TRAIN uniquement ;
     le test est seulement `transform`é (mots inconnus ignorés).
  3. Pour la validation croisée, utiliser make_pipeline(...) : le vectoriseur est ré-ajusté dans
     chaque pli sur le sous-train seulement (jamais d'IDF calculé sur le pli de validation).

Usage :
  python -m src.vectorization.vectorize_tfidf
  python -m src.vectorization.vectorize_tfidf --ngram-max 2 --max-features 20000 --min-df 2 --max-df 0.9
  python -m src.vectorization.vectorize_tfidf --check-explicit        # compare le TF-IDF explicite à scikit-learn
"""
import argparse
import csv
import json
import math
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple, Union

import joblib
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline

SEED = 42


# ---------------------------------------------------------------------
# Configuration du vectoriseur
# ---------------------------------------------------------------------
@dataclass
class TfidfConfig:
    ngram_range: Tuple[int, int] = (1, 1)           # (1,1) unigrammes ; (1,2) uni+bigrammes
    max_features: Optional[int] = None              # garde les N termes les plus fréquents (sur le train)
    min_df: Union[int, float] = 2                   # ignore les termes présents dans < min_df documents
    max_df: Union[int, float] = 0.9                 # ignore les termes présents dans > max_df (proportion)
    sublinear_tf: bool = True                       # tf -> 1 + log(tf) : atténue les mots très répétés
    norm: Optional[str] = "l2"                      # normalisation de chaque vecteur document
    smooth_idf: bool = True                         # idf lissé : ln((1+n)/(1+df)) + 1


# ---------------------------------------------------------------------
# 1) Chargement du corpus et découpage (AVANT tout calcul d'IDF)
# ---------------------------------------------------------------------
def load_corpus(path: Union[str, Path]) -> List[dict]:
    """Charge un .jsonl ou un .csv. Ne garde que les documents au statut 'ok' (ou sans statut)."""
    path = Path(path)
    if path.suffix == ".csv":
        with path.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    else:
        with path.open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
    kept = [r for r in rows if r.get("status", "ok") == "ok" and (r.get("text_clean") or "").strip()]
    if len(kept) < len(rows):
        print(f"[info] {len(rows) - len(kept)} document(s) vides ou trop courts écartés")
    return kept


def split_corpus(rows: List[dict], test_size: float = 0.2, seed: int = SEED) -> Tuple[List[dict], List[dict]]:
    """Retourne (train, test). Utilise la colonne `split` du Bloc 2 si elle existe (protocole commun
    du groupe) ; sinon découpe par livre (parent_id), stratifié par thème, avec une graine fixe."""
    if all(r.get("split") in ("train", "test") for r in rows):
        train = [r for r in rows if r["split"] == "train"]
        test = [r for r in rows if r["split"] == "test"]
    else:
        parents: Dict[str, str] = {}
        for r in rows:
            parents[r.get("parent_id") or r["id"]] = r["theme"]
        ids = sorted(parents)
        tr_ids, te_ids = train_test_split(ids, test_size=test_size, random_state=seed,
                                          stratify=[parents[i] for i in ids])
        te = set(te_ids)
        train = [r for r in rows if (r.get("parent_id") or r["id"]) not in te]
        test = [r for r in rows if (r.get("parent_id") or r["id"]) in te]
    if not train or not test:
        raise SystemExit("Découpage invalide : train ou test vide.")
    # garde-fou : aucun livre ne doit apparaître des deux côtés
    both = {r.get("parent_id") or r["id"] for r in train} & {r.get("parent_id") or r["id"] for r in test}
    if both:
        raise SystemExit(f"Fuite détectée : livres présents en train ET test : {sorted(both)[:5]}")
    return train, test


# ---------------------------------------------------------------------
# 2) Vectoriseur scikit-learn
# ---------------------------------------------------------------------
def build_vectorizer(cfg: TfidfConfig) -> TfidfVectorizer:
    """TfidfVectorizer configuré pour un texte DÉJÀ nettoyé (jetons séparés par des espaces).
    lowercase=False et tokenizer=str.split : on ne retouche pas le texte arabe prétraité."""
    return TfidfVectorizer(
        tokenizer=str.split, token_pattern=None, lowercase=False, preprocessor=None,
        ngram_range=cfg.ngram_range, max_features=cfg.max_features,
        min_df=cfg.min_df, max_df=cfg.max_df, sublinear_tf=cfg.sublinear_tf,
        norm=cfg.norm, smooth_idf=cfg.smooth_idf, use_idf=True,
    )


def make_pipeline(classifier, cfg: Optional[TfidfConfig] = None) -> Pipeline:
    """Pipeline TF-IDF + classifieur pour le Bloc 4. À utiliser avec cross_val_score / GridSearchCV :
    le TF-IDF est ré-appris dans chaque pli sur le sous-train seulement (pas de fuite)."""
    return Pipeline([("tfidf", build_vectorizer(cfg or TfidfConfig())), ("clf", classifier)])


def cv_splits(rows: List[dict], n_splits: int = 5, seed: int = SEED) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Plis de validation croisée stratifiés par thème, groupés par livre (les morceaux d'un même
    livre restent dans le même pli). Retourne des indices à appliquer sur la liste `rows`."""
    y = np.array([r["theme"] for r in rows])
    groups = np.array([r.get("parent_id") or r["id"] for r in rows])
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    yield from cv.split(np.zeros(len(rows)), y, groups)


@dataclass
class TfidfData:
    """Résultat de la vectorisation, réutilisable tel quel par le script d'évaluation."""
    X_train: sp.csr_matrix
    X_test: sp.csr_matrix
    y_train: np.ndarray
    y_test: np.ndarray
    ids_train: List[str]
    ids_test: List[str]
    vectorizer: TfidfVectorizer
    feature_names: np.ndarray
    config: TfidfConfig


def vectorize(train: List[dict], test: List[dict], cfg: TfidfConfig) -> TfidfData:
    """fit sur le TRAIN uniquement, transform sur train et test."""
    vec = build_vectorizer(cfg)
    try:
        X_train = vec.fit_transform([r["text_clean"] for r in train])   # <- seul endroit où l'IDF est appris
    except ValueError as e:
        raise SystemExit(f"Vocabulaire vide après filtrage ({e}). Baisse --min-df ou monte --max-df.")
    X_test = vec.transform([r["text_clean"] for r in test])             # <- test : transform uniquement
    return TfidfData(
        X_train=X_train.tocsr(), X_test=X_test.tocsr(),
        y_train=np.array([r["theme"] for r in train]), y_test=np.array([r["theme"] for r in test]),
        ids_train=[r["id"] for r in train], ids_test=[r["id"] for r in test],
        vectorizer=vec, feature_names=vec.get_feature_names_out(), config=cfg,
    )


# ---------------------------------------------------------------------
# 3) Informations et vérification qualitative
# ---------------------------------------------------------------------
def describe(data: TfidfData) -> dict:
    """Affiche et retourne les dimensions et statistiques utiles pour le rapport."""
    def density(X):
        return X.nnz / (X.shape[0] * X.shape[1])
    info = {
        "X_train_shape": data.X_train.shape, "X_test_shape": data.X_test.shape,
        "vocab_size": len(data.feature_names),
        "density_train": round(density(data.X_train), 4),
        "classes_train": dict(Counter(map(str, data.y_train))), "classes_test": dict(Counter(map(str, data.y_test))),
        "config": asdict(data.config),
    }
    print(f"Train : {info['X_train_shape']}  | Test : {info['X_test_shape']}")
    print(f"Vocabulaire (appris sur le train) : {info['vocab_size']} termes | densité train : {info['density_train']:.2%}")
    print(f"Classes train : {info['classes_train']} | test : {info['classes_test']}")
    return info


def top_terms_per_document(X: sp.csr_matrix, names: np.ndarray, ids: List[str], k: int = 10) -> Dict[str, List[Tuple[str, float]]]:
    """Les k termes au plus fort TF-IDF de chaque document."""
    out = {}
    for i, doc_id in enumerate(ids):
        row = X.getrow(i)
        order = row.data.argsort()[::-1][:k]
        out[doc_id] = [(names[row.indices[j]], round(float(row.data[j]), 4)) for j in order]
    return out


def top_terms_per_theme(X: sp.csr_matrix, y: np.ndarray, names: np.ndarray, k: int = 15) -> Dict[str, List[Tuple[str, float]]]:
    """Les k termes au plus fort TF-IDF MOYEN par thème (à calculer sur le train)."""
    out = {}
    for theme in sorted(set(y)):
        mean = np.asarray(X[y == theme].mean(axis=0)).ravel()
        top = mean.argsort()[::-1][:k]
        out[theme] = [(names[j], round(float(mean[j]), 4)) for j in top]
    return out


def print_top_terms(data: TfidfData, k_theme: int = 15, k_doc: int = 8, max_docs: int = 6) -> dict:
    """Affiche les top termes par thème (train) et par document ; retourne les deux dictionnaires."""
    by_theme = top_terms_per_theme(data.X_train, data.y_train, data.feature_names, k_theme)
    print("\n=== Termes les plus représentatifs par thème (TF-IDF moyen, train) ===")
    for theme, terms in by_theme.items():
        print(f"[{theme}] " + " | ".join(f"{t} ({s})" for t, s in terms))
    by_doc = top_terms_per_document(data.X_train, data.feature_names, data.ids_train, k_doc)
    print(f"\n=== Top termes par document (train, {max_docs} premiers) ===")
    for doc_id in list(by_doc)[:max_docs]:
        print(f"{doc_id}: " + " | ".join(f"{t} ({s})" for t, s in by_doc[doc_id]))
    return {"by_theme": by_theme, "by_doc": by_doc}


# ---------------------------------------------------------------------
# 4) TF-IDF explicite (pour illustrer les formules dans le rapport)
# ---------------------------------------------------------------------
def tfidf_explicit(docs: List[List[str]], sublinear: bool = False, smooth: bool = True,
                   vocab: Optional[List[str]] = None, idf: Optional[Dict[str, float]] = None):
    """TF-IDF « à la main », identique à scikit-learn (norme L2) :
         TF(t,d)  = nombre d'occurrences de t dans d           (ou 1 + ln(TF) si sublinear)
         IDF(t)   = ln((1 + n) / (1 + df(t))) + 1               (IDF lissé, n = nb de documents)
         w(t,d)   = TF(t,d) * IDF(t), puis vecteur divisé par sa norme L2.
       (Variante « manuel » : TF = occurrences / longueur du document ; non utilisée ici pour
        rester comparable à scikit-learn.)
       Pour appliquer au TEST sans fuite : passer vocab et idf appris sur le train.
       Retourne (matrice numpy, vocab, idf)."""
    n = len(docs)
    if idf is None:
        df = Counter(t for d in docs for t in set(d))
        vocab = sorted(df)
        idf = {t: (math.log((1 + n) / (1 + df[t])) + 1) if smooth else (math.log(n / df[t]) + 1) for t in vocab}
    index = {t: j for j, t in enumerate(vocab)}
    M = np.zeros((n, len(vocab)))
    for i, d in enumerate(docs):
        for t, c in Counter(d).items():
            if t in index:                                    # mot inconnu du train : ignoré
                tf = 1 + math.log(c) if sublinear else c
                M[i, index[t]] = tf * idf[t]
    norms = np.linalg.norm(M, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return M / norms, vocab, idf


def check_explicit_against_sklearn(train: List[dict], sublinear: bool = True) -> float:
    """Écart maximal entre le TF-IDF explicite et scikit-learn sur un petit échantillon (≈ 1e-16 attendu)."""
    docs = [r["text_clean"].split() for r in train[:6]]
    M, vocab, _ = tfidf_explicit(docs, sublinear=sublinear)
    vec = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False, sublinear_tf=sublinear,
                          norm="l2", smooth_idf=True, use_idf=True, vocabulary=vocab)
    S = vec.fit_transform([" ".join(d) for d in docs]).toarray()
    diff = float(np.abs(M - S).max())
    print(f"[vérif] écart max TF-IDF explicite vs scikit-learn : {diff:.2e}")
    return diff


# ---------------------------------------------------------------------
# Sauvegarde / rechargement (pour le Bloc 4)
# ---------------------------------------------------------------------
def save_artifacts(data: TfidfData, out_dir: Union[str, Path]) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sp.save_npz(out / "X_train.npz", data.X_train)
    sp.save_npz(out / "X_test.npz", data.X_test)
    np.save(out / "y_train.npy", data.y_train)
    np.save(out / "y_test.npy", data.y_test)
    (out / "ids_train.json").write_text(json.dumps(data.ids_train), encoding="utf-8")
    (out / "ids_test.json").write_text(json.dumps(data.ids_test), encoding="utf-8")
    (out / "vocabulary.json").write_text(json.dumps(list(data.feature_names), ensure_ascii=False), encoding="utf-8")
    (out / "config.json").write_text(json.dumps(asdict(data.config)), encoding="utf-8")
    joblib.dump(data.vectorizer, out / "vectorizer.joblib")
    print(f"Artefacts sauvegardés dans {out}/")


def load_artifacts(out_dir: Union[str, Path]) -> TfidfData:
    """Recharge ce que save_artifacts a écrit (utilisé par le script d'évaluation du Bloc 4)."""
    out = Path(out_dir)
    vec = joblib.load(out / "vectorizer.joblib")
    raw = json.loads((out / "config.json").read_text(encoding="utf-8"))
    raw["ngram_range"] = tuple(raw["ngram_range"])      # JSON stocke les tuples en listes
    cfg = TfidfConfig(**raw)
    return TfidfData(
        X_train=sp.load_npz(out / "X_train.npz").tocsr(), X_test=sp.load_npz(out / "X_test.npz").tocsr(),
        y_train=np.load(out / "y_train.npy", allow_pickle=False), y_test=np.load(out / "y_test.npy", allow_pickle=False),
        ids_train=json.loads((out / "ids_train.json").read_text(encoding="utf-8")),
        ids_test=json.loads((out / "ids_test.json").read_text(encoding="utf-8")),
        vectorizer=vec, feature_names=vec.get_feature_names_out(), config=cfg,
    )


# ---------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------
def _num(s: str) -> Union[int, float]:
    """'2' -> 2 (nombre de documents) ; '0.9' -> 0.9 (proportion)."""
    return float(s) if "." in s else int(s)


def main() -> None:
    ap = argparse.ArgumentParser(description="Vectorisation TF-IDF (Étudiant 2)")
    ap.add_argument("--input", default="data/processed/student_2_preprocessed.jsonl")
    ap.add_argument("--out-dir", default="data/processed/tfidf")
    ap.add_argument("--ngram-min", type=int, default=1)
    ap.add_argument("--ngram-max", type=int, default=1)
    ap.add_argument("--max-features", type=int, default=None)
    ap.add_argument("--min-df", type=_num, default=2)
    ap.add_argument("--max-df", type=_num, default=0.9)
    ap.add_argument("--no-sublinear", action="store_true", help="désactive tf -> 1 + log(tf)")
    ap.add_argument("--test-size", type=float, default=0.2, help="utilisé seulement si pas de colonne split")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--top-k", type=int, default=15)
    ap.add_argument("--check-explicit", action="store_true")
    args = ap.parse_args()

    cfg = TfidfConfig(ngram_range=(args.ngram_min, args.ngram_max), max_features=args.max_features,
                      min_df=args.min_df, max_df=args.max_df, sublinear_tf=not args.no_sublinear)
    rows = load_corpus(args.input)
    train, test = split_corpus(rows, args.test_size, args.seed)        # 1) découpage d'abord
    print(f"{len(rows)} documents -> train {len(train)} / test {len(test)}")
    data = vectorize(train, test, cfg)                                  # 2) fit sur le train seulement
    describe(data)
    print_top_terms(data, k_theme=args.top_k)
    if args.check_explicit:
        check_explicit_against_sklearn(train, cfg.sublinear_tf)
    save_artifacts(data, args.out_dir)


if __name__ == "__main__":
    main()
