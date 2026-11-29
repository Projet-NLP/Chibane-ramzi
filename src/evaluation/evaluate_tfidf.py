#!/usr/bin/env python3
"""
evaluate_tfidf.py (v2) : évaluation rigoureuse des 5 classifieurs de Sabri et al. (2022)
sur TF-IDF (Étudiant 2, Bloc 4).

Entrée  : data/processed/student_2_preprocessed.jsonl (Bloc 2) ; data/processed/tfidf/config.json (paramètres TF-IDF du Bloc 3)
Sortie  : results/tables/ et results/figures/ (fichiers préfixés student_2_tfidf_)
  PROTOCOLE A : découpage train/test (colonne `split` du Bloc 2 : 80/20 par livre, stratifié, seed 42)
    tables/..._results.csv / .json   5 modèles : 7 métriques, temps, IC95 % de l'accuracy, matrice de confusion
    tables/..._predictions.csv       id, vrai thème, prédiction de chaque modèle
    tables/..._top_terms_svm.json    termes les plus influents du SVM (contrôle qualitatif)
    figures/..._comparison_metrics.png   figures/..._confusion_matrices.png
  PROTOCOLE B : validation croisée stratifiée répétée (plus fiable : tous les livres sont testés)
    tables/..._results_cv.csv / .json    moyenne ± écart-type sur les plis
    tables/..._cv_folds.csv              résultat de chaque pli
    tables/..._hard_documents.csv        livres le plus souvent mal classés
    figures/..._comparison_metrics_cv.png   figures/..._confusion_matrices_cv.png
  CONTRÔLES
    tables/..._audit.json                équilibre des classes, doublons, auteurs partagés, voisins proches...
    tables/..._sanity_permutation.csv    CV avec étiquettes mélangées : doit donner ≈ 50 % (sinon : fuite)

Garanties anti-fuite :
  * Chaque modèle est un sklearn Pipeline(TF-IDF -> classifieur) : le vocabulaire et les IDF sont
    appris par `fit` sur le train (ou le sous-train du pli) seulement.
  * Les 5 modèles voient exactement les mêmes documents train / test et les mêmes plis.
  * random_state = 42 partout.

Usage :
  python -m src.evaluation.evaluate_tfidf
  python -m src.evaluation.evaluate_tfidf --cv-repeats 10 --svm svc
  python -m src.evaluation.evaluate_tfidf --no-cv --sanity-shuffles 0      # train/test seulement (rapide)
"""
import argparse
import hashlib
import json
import shutil
import tempfile
import time
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

from src.vectorization import vectorize_tfidf as vt   # Bloc 3 : TfidfConfig, build_vectorizer, load_corpus, split_corpus

SEED = 42
STUDENT_ID = "student_2"
REPRESENTATION = "tfidf"       # les autres étudiants : "count", "word2vec" -> même format de résultats
METRICS = ["accuracy", "precision_macro", "recall_macro", "f1_macro",
           "precision_weighted", "recall_weighted", "f1_weighted"]


# ---------------------------------------------------------------------
# 1) Les 5 modèles de l'article (hyperparamètres documentés, identiques pour tous les protocoles)
# ---------------------------------------------------------------------
def get_models(n_train: int, seed: int = SEED, svm: str = "linear") -> "OrderedDict[str, object]":
    """Les 5 classifieurs, adaptés aux matrices creuses TF-IDF de grande dimension."""
    svm_model = (
        LinearSVC(C=1.0, random_state=seed, max_iter=10000)      # SVM linéaire : rapide sur matrices creuses
        if svm == "linear" else SVC(kernel="linear", C=1.0, random_state=seed)
    )
    return OrderedDict([
        ("SVM", svm_model),
        ("Decision Tree", DecisionTreeClassifier(random_state=seed)),                    # profondeur libre
        ("Random Forest", RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed)),
        # KNN : similarité cosinus (adaptée au TF-IDF normalisé L2) ; k=5 réduit si train très petit
        ("KNN", KNeighborsClassifier(n_neighbors=max(1, min(5, n_train)), metric="cosine", algorithm="brute")),
        # C=10 : vecteurs L2-normalisés de petites valeurs ; avec C=1 la régularisation serait trop forte
        ("Logistic Regression", LogisticRegression(C=10.0, max_iter=1000, random_state=seed)),
    ])


def make_pipe(clf, tfidf_cfg: "vt.TfidfConfig", memory=None) -> Pipeline:
    """TF-IDF -> classifieur. `memory` met en cache l'étape TF-IDF (même pli = même ajustement),
    sans jamais mélanger des plis différents (la clé de cache contient les données d'entrée)."""
    return Pipeline([("tfidf", vt.build_vectorizer(tfidf_cfg)), ("clf", clf)], memory=memory)


# ---------------------------------------------------------------------
# Utilitaires de métriques
# ---------------------------------------------------------------------
def compute_metrics(y_true, y_pred) -> dict:
    out = {"accuracy": float(accuracy_score(y_true, y_pred))}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average=avg, zero_division=0)
        out.update({f"precision_{avg}": float(p), f"recall_{avg}": float(r), f"f1_{avg}": float(f)})
    return out


def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Intervalle de confiance à 95 % (Wilson) d'une proportion k/n : montre l'incertitude d'un petit test."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(c - h), float(c + h)


# ---------------------------------------------------------------------
# 2) PROTOCOLE A : train / test (mêmes documents pour les 5 modèles)
# ---------------------------------------------------------------------
def run_train_test(train: List[dict], test: List[dict], cfg, labels: List[str], seed: int, svm: str):
    X_txt_tr, X_txt_te = [r["text_clean"] for r in train], [r["text_clean"] for r in test]
    y_tr, y_te = np.array([r["theme"] for r in train]), np.array([r["theme"] for r in test])

    # TF-IDF "de référence" (fit sur le train seul) : sert aux temps du classifieur seul et à l'audit
    vec = vt.build_vectorizer(cfg)
    t0 = time.perf_counter()
    Xtr = vec.fit_transform(X_txt_tr)
    tfidf_fit_time = time.perf_counter() - t0
    Xte = vec.transform(X_txt_te)

    results, preds, pipes = [], pd.DataFrame({"id": [r["id"] for r in test], "y_true": y_te}), {}
    for name, clf in get_models(len(train), seed, svm).items():
        # Prédictions officielles : via le Pipeline (aucune fuite possible)
        pipe = make_pipe(clone(clf), cfg)
        t0 = time.perf_counter()
        pipe.fit(X_txt_tr, y_tr)
        pipeline_train_time = time.perf_counter() - t0
        y_pred = pipe.predict(X_txt_te)
        # Temps du classifieur seul sur la matrice TF-IDF (comparable entre représentations)
        c2 = clone(clf)
        t0 = time.perf_counter()
        c2.fit(Xtr, y_tr)
        train_time = time.perf_counter() - t0
        t0 = time.perf_counter()
        y_pred2 = c2.predict(Xte)
        predict_time = time.perf_counter() - t0
        if not np.array_equal(y_pred, y_pred2):
            print(f"[avertissement] {name} : pipeline et classifieur seul divergent")

        row = {"representation": REPRESENTATION, "model": name, **compute_metrics(y_te, y_pred),
               "train_time_s": train_time, "predict_time_s": predict_time,
               "n_train": len(train), "n_test": len(test), "n_features": int(Xtr.shape[1]),
               "seed": seed, "student_id": STUDENT_ID,
               "pipeline_train_time_s": pipeline_train_time, "tfidf_fit_time_s": tfidf_fit_time}
        lo, hi = wilson_ci(int((y_pred == y_te).sum()), len(y_te))
        row["accuracy_ci95_low"], row["accuracy_ci95_high"] = lo, hi
        p, r, f, s = precision_recall_fscore_support(y_te, y_pred, labels=labels, zero_division=0)
        row["per_class"] = {l: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                            for i, l in enumerate(labels)}
        row["confusion_matrix"] = confusion_matrix(y_te, y_pred, labels=labels).tolist()  # lignes = vrai
        row["labels"] = labels
        results.append(row)
        preds[name] = y_pred
        pipes[name] = pipe
        print(f"{name:<20} acc={row['accuracy']:.3f} [IC95 {lo:.2f}-{hi:.2f}]  F1(macro)={row['f1_macro']:.3f}  "
              f"train={train_time:.3f}s  predict={predict_time:.4f}s")
    return results, preds, pipes, (vec, Xtr, Xte)


def top_terms_svm(pipe: Pipeline, k: int = 20) -> dict:
    """Termes les plus influents du SVM linéaire : contrôle qualitatif (mots-thèmes attendus, pas de bruit)."""
    clf = pipe.named_steps["clf"]
    names = pipe.named_steps["tfidf"].get_feature_names_out()
    coef = clf.coef_.toarray() if sp.issparse(clf.coef_) else np.asarray(clf.coef_)
    classes = list(clf.classes_)
    if coef.shape[0] == 1:                     # binaire : une seule ligne, positive = classes[1]
        coef = np.vstack([-coef[0], coef[0]])
    return {c: list(names[coef[i].argsort()[::-1][:k]]) for i, c in enumerate(classes)}


# ---------------------------------------------------------------------
# 3) PROTOCOLE B : validation croisée stratifiée répétée, groupée par livre
# ---------------------------------------------------------------------
def run_cv(rows: List[dict], cfg, labels: List[str], n_splits: int, n_repeats: int, seed: int, svm: str,
           y_override: Optional[np.ndarray] = None, tag: str = "cv"):
    """Chaque pli : Pipeline neuf, TF-IDF appris sur le sous-train seulement. Mêmes plis pour les 5 modèles.
    Plis stratifiés par thème et groupés par livre (parent_id) : jamais un livre des deux côtés."""
    texts = np.array([r["text_clean"] for r in rows], dtype=object)
    y = np.array([r["theme"] for r in rows]) if y_override is None else y_override
    groups = np.array([r.get("parent_id") or r["id"] for r in rows])
    tmp = tempfile.mkdtemp(prefix="tfidf_cache_")
    memory = joblib.Memory(tmp, verbose=0)
    records = []
    pred_rep0 = {}
    errors = {}
    try:
        for rep in range(n_repeats):
            cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + rep)
            for fold, (tr, va) in enumerate(cv.split(texts, y, groups)):
                for name, clf in get_models(len(tr), seed, svm).items():
                    pipe = make_pipe(clone(clf), cfg, memory)
                    pipe.fit(list(texts[tr]), y[tr])
                    pred = pipe.predict(list(texts[va]))
                    records.append({"model": name, "repeat": rep, "fold": fold, "n_val": len(va),
                                    **compute_metrics(y[va], pred)})
                    if y_override is None:
                        errors.setdefault(name, np.zeros(len(rows)))[va] += (pred != y[va])
                        if rep == 0:
                            pred_rep0.setdefault(name, np.empty(len(rows), dtype=object))[va] = pred
            print(f"[{tag}] répétition {rep + 1}/{n_repeats} terminée")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return pd.DataFrame(records), pred_rep0, errors


def summarize_cv(folds: pd.DataFrame, n_splits: int, n_repeats: int) -> pd.DataFrame:
    rows = []
    for name, g in folds.groupby("model", sort=False):
        row = {"model": name, "representation": REPRESENTATION, "student_id": STUDENT_ID,
               "cv_folds": n_splits, "cv_repeats": n_repeats, "n_evaluations": len(g)}
        for m in METRICS:
            row[f"{m}_mean"], row[f"{m}_std"] = float(g[m].mean()), float(g[m].std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# 4) Audit du corpus et contrôles anti-fuite
# ---------------------------------------------------------------------
def audit_corpus(all_rows, train, test, vec, Xtr, Xte, near_dup_threshold: float = 0.8) -> dict:
    a = {}
    themes = Counter(r["theme"] for r in all_rows)
    a["n_documents"] = len(all_rows)
    a["class_counts"] = dict(themes)
    a["class_balance_min_over_max"] = round(min(themes.values()) / max(themes.values()), 3)
    a["split_counts"] = {f"{t}/{s}": n for (t, s), n in Counter((r["theme"], r["split"]) for r in all_rows).items()}
    a["duplicates"] = {k: [v for v, n in Counter(r[k] for r in all_rows).items() if n > 1] for k in ("id", "url", "title")}
    a["duplicate_texts"] = [h for h, n in Counter(hashlib.md5(r["text_clean"].encode()).hexdigest() for r in all_rows).items() if n > 1]
    a["ids_in_several_themes"] = [i for i in {r["id"] for r in all_rows}
                                  if len({r["theme"] for r in all_rows if r["id"] == i}) > 1]
    a["train_test_id_overlap"] = sorted({r["id"] for r in train} & {r["id"] for r in test})
    # auteurs : un même auteur en train et en test peut gonfler les scores (style, vocabulaire, sujets proches)
    by_auth = {}
    for r in all_rows:
        by_auth.setdefault(r["author"], Counter())[r["split"]] += 1
    a["authors_with_several_books"] = {k: dict(v) for k, v in by_auth.items() if sum(v.values()) > 1}
    a["authors_in_train_and_test"] = [k for k, v in by_auth.items() if v["train"] and v["test"]]
    a["test_books_sharing_author_with_train"] = sum(1 for r in test if by_auth[r["author"]]["train"] > 0)
    # proximité test -> train (cosinus sur vecteurs L2) : détecte quasi-doublons et voisins trop proches
    S = (Xte @ Xtr.T).toarray()
    nn = []
    for i, r in enumerate(test):
        j = int(S[i].argmax())
        nn.append({"test_id": r["id"], "nearest_train_id": train[j]["id"], "cosine": round(float(S[i, j]), 3),
                   "same_author": train[j]["author"] == r["author"], "same_theme": train[j]["theme"] == r["theme"]})
    a["nearest_train_neighbor"] = nn
    a["max_cosine_test_to_train"] = round(max(x["cosine"] for x in nn), 3)
    Xall = sp.vstack([Xtr, Xte]).tocsr()
    G = (Xall @ Xall.T).toarray()
    np.fill_diagonal(G, 0)
    A = train + test
    a["near_duplicate_pairs"] = [{"a": A[i]["id"], "b": A[j]["id"], "cosine": round(float(G[i, j]), 3)}
                                 for i in range(len(A)) for j in range(i + 1, len(A)) if G[i, j] >= near_dup_threshold]
    # vocabulaire appris sur le train seul : part des occurrences du test couvertes
    voc = vec.vocabulary_
    tot = cov = 0
    for r in test:
        toks = r["tokens"] if r.get("tokens") else r["text_clean"].split()
        tot += len(toks)
        cov += sum(1 for t in toks if t in voc)
    a["test_token_coverage_by_train_vocab"] = round(cov / max(tot, 1), 3)
    a["vocab_size"] = len(voc)
    a["n_test"] = len(test)
    a["ratio_features_per_train_doc"] = round(len(voc) / max(len(train), 1))
    return a


def print_audit(a: dict) -> None:
    print("\n=== AUDIT DU CORPUS ===")
    print(f"Documents : {a['n_documents']} | classes : {a['class_counts']} (équilibre min/max = {a['class_balance_min_over_max']})")
    print(f"Split : {a['split_counts']}")
    print(f"Doublons id/url/titre : {[len(v) for v in a['duplicates'].values()]} | textes identiques : {len(a['duplicate_texts'])} "
          f"| ids dans 2 thèmes : {len(a['ids_in_several_themes'])} | recouvrement train/test : {len(a['train_test_id_overlap'])}")
    print(f"Livres du test dont l'auteur est aussi dans le train : {a['test_books_sharing_author_with_train']}/{a['n_test']}")
    print(f"Cosinus max test->train : {a['max_cosine_test_to_train']} | paires quasi-doublons (≥0.8) : {len(a['near_duplicate_pairs'])}")
    print(f"Couverture des occurrences du test par le vocabulaire du train : {a['test_token_coverage_by_train_vocab']:.1%} "
          f"| {a['vocab_size']} termes pour {a['n_documents'] - a['n_test']} documents d'entraînement")
    if a["n_test"] < 30:
        print(f"[ATTENTION] jeu de test de {a['n_test']} documents : 1 erreur = {100 / a['n_test']:.0f} points ; "
              "voir les IC95 % et la validation croisée.")


# ---------------------------------------------------------------------
# 5) Graphiques
# ---------------------------------------------------------------------
INK, INK_SOFT, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = {"Accuracy": "#257de0", "Précision (macro)": "#f47230", "Rappel (macro)": "#00b894", "F1 (macro)": "#f2a600"}
METRIC_COLS = {"Accuracy": "accuracy", "Précision (macro)": "precision_macro",
               "Rappel (macro)": "recall_macro", "F1 (macro)": "f1_macro"}


def plot_metrics(models: List[str], values: Dict[str, List[float]], out_path: Path, title: str,
                 errors: Optional[Dict[str, List[float]]] = None) -> None:
    """Barres groupées (4 métriques x 5 modèles), valeurs écrites ; barres d'erreur = écart-type (CV)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=150)
    n, width = len(METRIC_COLS), 0.19
    x = np.arange(len(models))
    for k, label in enumerate(METRIC_COLS):
        vals = np.array(values[label])
        err = np.array(errors[label]) if errors else None
        pos = x + (k - (n - 1) / 2) * width
        bars = ax.bar(pos, vals, width * 0.92, label=label, color=SERIES[label], edgecolor="white", linewidth=1.5,
                      yerr=err, error_kw={"ecolor": INK_SOFT, "elinewidth": 0.9, "capsize": 2})
        for i, b in enumerate(bars):
            top = vals[i] + (err[i] if err is not None else 0)
            ax.text(b.get_x() + b.get_width() / 2, min(top, 1.0) + 0.012, f"{vals[i]:.2f}", ha="center", va="bottom",
                    fontsize=7.5, color=INK_SOFT)
    ax.set_xticks(x, models, color=INK, fontsize=10)
    ax.set_ylim(0, 1.12)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.tick_params(axis="y", colors=INK_SOFT, labelsize=9)
    ax.set_ylabel("Score", color=INK_SOFT)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_title(title, color=INK, fontsize=12, loc="left", pad=28)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)


def plot_confusions(cms: Dict[str, np.ndarray], labels: List[str], out_path: Path, subtitle: Dict[str, str]) -> None:
    """Une matrice de confusion par modèle (lignes = thème réel, colonnes = prédit), effectifs annotés."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("bleu", ["#eaf2fc", "#257de0", "#0d3f80"])  # une teinte, clair -> foncé
    ncols = min(3, len(cms))
    nrows = int(np.ceil(len(cms) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.9 * nrows), dpi=150, squeeze=False)
    vmax = max(int(c.max()) for c in cms.values()) or 1
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (name, cm) in zip(axes.ravel(), cms.items()):
        ax.axis("on")
        ax.imshow(cm, cmap=cmap, vmin=0, vmax=vmax)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", fontsize=13, fontweight="bold",
                        color="white" if cm[i, j] > vmax * 0.5 else INK)
        ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right", color=INK_SOFT, fontsize=9)
        ax.set_yticks(range(len(labels)), labels, color=INK_SOFT, fontsize=9)
        ax.set_xlabel("Thème prédit", color=INK_SOFT, fontsize=9)
        ax.set_ylabel("Thème réel", color=INK_SOFT, fontsize=9)
        ax.set_title(f"{name} ({subtitle[name]})", color=INK, fontsize=11, loc="left")
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------
TT_CSV_COLUMNS = ["representation", "model", "accuracy", "precision_macro", "recall_macro", "f1_macro",
                  "precision_weighted", "recall_weighted", "f1_weighted", "train_time_s", "predict_time_s",
                  "n_train", "n_test", "n_features", "seed", "student_id",
                  "accuracy_ci95_low", "accuracy_ci95_high", "pipeline_train_time_s", "tfidf_fit_time_s"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Évaluation rigoureuse des 5 classifieurs sur TF-IDF (Étudiant 2)")
    ap.add_argument("--input", default="data/processed/student_2_preprocessed.jsonl", help="corpus prétraité (Bloc 2)")
    ap.add_argument("--tfidf-dir", default="data/processed/tfidf", help="dossier du Bloc 3 (lit config.json si présent)")
    ap.add_argument("--out-dir", default="results", help="dossier de sortie (sous-dossiers tables/ et figures/)")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--svm", choices=["linear", "svc"], default="linear")
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--cv-repeats", type=int, default=5, help="répétitions de la validation croisée")
    ap.add_argument("--no-cv", action="store_true", help="ne pas faire la validation croisée")
    ap.add_argument("--sanity-shuffles", type=int, default=2, help="contrôle à étiquettes mélangées (0 = désactivé)")
    args = ap.parse_args()

    np.random.seed(args.seed)
    cfg_path = Path(args.tfidf_dir) / "config.json"
    if cfg_path.exists():
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        raw["ngram_range"] = tuple(raw["ngram_range"])
        cfg = vt.TfidfConfig(**raw)
    else:
        cfg = vt.TfidfConfig()
    print(f"TF-IDF : {cfg}")

    rows = vt.load_corpus(args.input)
    train, test = vt.split_corpus(rows)                       # colonne `split` du Bloc 2 + garde-fou anti-fuite
    labels = sorted({r["theme"] for r in rows})
    out_dir = Path(args.out_dir)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    def TAB(name: str) -> Path:     # tableaux : results/tables/student_2_tfidf_<nom>
        return out_dir / "tables" / f"{STUDENT_ID}_{REPRESENTATION}_{name}"

    def FIG(name: str) -> Path:     # figures : results/figures/student_2_tfidf_<nom>
        return out_dir / "figures" / f"{STUDENT_ID}_{REPRESENTATION}_{name}"
    print(f"{len(rows)} documents -> train {len(train)} / test {len(test)} | classes : {labels}\n")

    # ---------------- Protocole A : train / test ----------------
    print("=== PROTOCOLE A : train / test ===")
    results, preds, pipes, (vec, Xtr, Xte) = run_train_test(train, test, cfg, labels, args.seed, args.svm)
    df = pd.DataFrame(results)[TT_CSV_COLUMNS]
    df.round(4).to_csv(TAB("results.csv"), index=False, encoding="utf-8")
    TAB("results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    preds.to_csv(TAB("predictions.csv"), index=False, encoding="utf-8")
    TAB("top_terms_svm.json").write_text(
        json.dumps(top_terms_svm(pipes["SVM"]), ensure_ascii=False, indent=2), encoding="utf-8")

    models = [r["model"] for r in results]
    r0 = results[0]
    try:
        plot_metrics(models, {l: [r[c] for r in results] for l, c in METRIC_COLS.items()},
                     FIG("comparison_metrics.png"),
                     f"TF-IDF, protocole train/test ({r0['n_test']} documents de test, {r0['n_features']} termes)")
        plot_confusions({r["model"]: np.array(r["confusion_matrix"]) for r in results}, labels,
                        FIG("confusion_matrices.png"), {r["model"]: f"acc. {r['accuracy']:.2f}" for r in results})
    except ImportError:
        print("[avertissement] matplotlib absent : pip install matplotlib (graphiques non générés)")

    # ---------------- Audit ----------------
    audit = audit_corpus(rows, train, test, vec, Xtr, Xte)
    TAB("audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print_audit(audit)

    # ---------------- Protocole B : validation croisée ----------------
    if not args.no_cv and args.cv_repeats > 0:
        print(f"\n=== PROTOCOLE B : validation croisée {args.cv_folds} plis x {args.cv_repeats} répétitions ===")
        folds, pred0, errors = run_cv(rows, cfg, labels, args.cv_folds, args.cv_repeats, args.seed, args.svm)
        folds.round(4).to_csv(TAB("cv_folds.csv"), index=False, encoding="utf-8")
        cv = summarize_cv(folds, args.cv_folds, args.cv_repeats)
        cv.round(4).to_csv(TAB("results_cv.csv"), index=False, encoding="utf-8")
        TAB("results_cv.json").write_text(json.dumps(cv.to_dict("records"), ensure_ascii=False, indent=2),
                                                 encoding="utf-8")
        y_all = np.array([r["theme"] for r in rows])
        cms = {m: confusion_matrix(y_all, pred0[m].astype(str), labels=labels) for m in pred0}   # chaque livre testé 1 fois
        # livres les plus souvent mal classés (taux d'erreur sur les répétitions)
        hard = pd.DataFrame({"id": [r["id"] for r in rows], "title": [r["title"] for r in rows],
                             "author": [r["author"] for r in rows], "theme": y_all})
        for m, e in errors.items():
            hard[m] = (e / args.cv_repeats).round(2)
        hard["mean_error_rate"] = hard[list(errors)].mean(axis=1).round(3)
        hard = hard[hard["mean_error_rate"] > 0].sort_values("mean_error_rate", ascending=False)
        hard.to_csv(TAB("hard_documents.csv"), index=False, encoding="utf-8")
        try:
            plot_metrics(models, {l: list(cv[f"{c}_mean"]) for l, c in METRIC_COLS.items()},
                         FIG("comparison_metrics_cv.png"),
                         f"TF-IDF, validation croisée {args.cv_folds}x{args.cv_repeats} (moyenne ± écart-type)",
                         errors={l: list(cv[f"{c}_std"]) for l, c in METRIC_COLS.items()})
            plot_confusions(cms, labels, FIG("confusion_matrices_cv.png"),
                            {m: f"acc. {np.trace(c) / c.sum():.2f}, {int(c.sum())} livres" for m, c in cms.items()})
        except ImportError:
            pass
        print("\n" + cv[["model", "accuracy_mean", "accuracy_std", "f1_macro_mean", "f1_macro_std"]].round(3).to_string(index=False))
        if len(hard):
            print("\nLivres les plus souvent mal classés :")
            print(hard.head(5)[["id", "theme", "author", "mean_error_rate"]].to_string(index=False))

        # ---------------- Contrôle : étiquettes mélangées ----------------
        if args.sanity_shuffles > 0:
            print("\n=== CONTRÔLE : étiquettes mélangées (attendu : autour de 0.50, parfois en dessous avec si peu de livres ; une fuite donnerait > 0.65) ===")
            rng = np.random.RandomState(args.seed)
            y_true = np.array([r["theme"] for r in rows])
            sans = []
            for s in range(args.sanity_shuffles):
                f_s, _, _ = run_cv(rows, cfg, labels, args.cv_folds, 1, args.seed + 100 + s, args.svm,
                                   y_override=rng.permutation(y_true), tag=f"permutation {s + 1}")
                sans.append(f_s)
            sdf = pd.concat(sans).groupby("model", sort=False)["accuracy"].agg(["mean", "std"]).reset_index()
            sdf.columns = ["model", "accuracy_shuffled_mean", "accuracy_shuffled_std"]
            sdf.round(4).to_csv(TAB("sanity_permutation.csv"), index=False, encoding="utf-8")
            print(sdf.round(3).to_string(index=False))
            if (sdf["accuracy_shuffled_mean"] > 0.65).any():
                print("[ALERTE] un modèle dépasse nettement le hasard avec des étiquettes mélangées : fuite possible.")

    print("\n" + df[["model", "accuracy", "precision_macro", "recall_macro", "f1_macro", "train_time_s", "predict_time_s"]]
          .round(3).to_string(index=False))
    print(f"\nRésultats dans {out_dir}/")


if __name__ == "__main__":
    main()
