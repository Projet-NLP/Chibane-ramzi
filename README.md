# Classification thématique de livres arabes : partie Étudiant 2 (TF-IDF)

Mini-projet de **Natural Language Processing**, Master 2 HPC, USTHB (2026/2027, Dr S. Kali Ali).
Le projet s'appuie sur l'article de T. Sabri, O. El Beggar et M. Kissi, *Comparative study of Arabic text
classification using feature vectorization methods*, Procedia Computer Science 198 (2022) 269-275, qui
compare 5 classifieurs (SVM, arbre de décision, forêt aléatoire, KNN, régression logistique) sur
3 représentations de textes (comptage de mots, TF-IDF, word2vec).

Ce dépôt contient le travail de l'**Étudiant 2** :

* collecte de **2 thèmes** de livres arabes sur [safahat.org](https://www.safahat.org) (Fondation Hindawi) : **histoire** et **philosophie**, 25 livres chacun ;
* prétraitement du texte arabe ;
* représentation **TF-IDF** (représentation n°2 de l'article) ;
* entraînement et évaluation des **5 classifieurs** de l'article.

## Structure du dépôt

```
.
├── README.md
├── requirements.txt
├── data/
│   ├── README.md                  description du corpus, droits, reconstruction
│   └── metadata/student_2_books.csv   index des 50 livres (sans le texte)
├── src/
│   ├── scraping/
│   │   ├── scraper_safahat.py     collecte automatique (reprise, pauses, robots.txt)
│   │   └── export_metadata.py     export des métadonnées du corpus
│   ├── preprocessing/preprocess_arabic.py   nettoyage, normalisation, tokens, découpage train/test
│   ├── vectorization/vectorize_tfidf.py     TF-IDF (scikit-learn + version explicite)
│   └── evaluation/evaluate_tfidf.py         5 classifieurs, métriques, graphiques, audit
├── results/
│   ├── tables/                    résultats (CSV/JSON)
│   └── figures/                   graphiques (PNG)
└── docs/protocole_et_audit.md     protocole expérimental et contrôles de fiabilité
```

Les dossiers `data/raw/`, `data/processed/` (textes, textes nettoyés, matrices TF-IDF) sont créés
localement par les scripts mais **ne sont pas versionnés** (voir [Droits sur les données](#droits-sur-les-données)).

## Installation

Python 3.9 ou plus récent (testé avec Python 3.13).

```bash
git clone https://github.com/Projet-NLP/Chibane-ramzi.git
cd Chibane-ramzi
python -m venv .venv
.venv\Scripts\activate          # Windows ; sous Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt
```

## Utilisation

Toutes les commandes se lancent **depuis la racine du dépôt**.

**1. Collecte** (environ 1 à 2 heures pour 50 livres : une requête par chapitre, avec pauses)

```bash
python -m src.scraping.scraper_safahat --limit 2 --contact ton.email@univ    # test rapide : 2 livres par thème
python -m src.scraping.scraper_safahat --limit 25 --contact ton.email@univ   # collecte complète
python -m src.scraping.export_metadata                                       # écrit data/metadata/student_2_books.csv
```

Le script écrit `data/raw/student_2_books.jsonl` livre par livre. S'il s'arrête, relancer la même
commande reprend là où il en était. `--inspect <URL>` affiche la structure d'une page (utile si le site change).
Il respecte `robots.txt` et attend 1,5 à 3,5 s entre deux requêtes.

**2. Prétraitement**

```bash
python -m src.preprocessing.preprocess_arabic
```

Produit `data/processed/student_2_preprocessed.jsonl` avec `text_raw`, `text_clean`, `tokens`, `status` et `split`.
Options : `--normalize-ta-marbuta`, `--no-stopwords`, `--custom-stopwords fichier.txt`, `--min-tokens`, `--chunk-size`.

**3. Vectorisation TF-IDF**

```bash
python -m src.vectorization.vectorize_tfidf --check-explicit
```

Produit les matrices dans `data/processed/tfidf/`. Options : `--ngram-max 2`, `--max-features`, `--min-df`, `--max-df`.
`--check-explicit` compare une implémentation TF-IDF écrite à la main aux résultats de scikit-learn.

**4. Évaluation des 5 classifieurs**

```bash
python -m src.evaluation.evaluate_tfidf
```

Écrit les tableaux dans `results/tables/` et les graphiques dans `results/figures/`
(durée : quelques minutes ; `--no-cv --sanity-shuffles 0` pour le protocole train/test seul).

## Corpus

| Thème | Catégorie Safahat | Livres | Entraînement | Test |
|---|---|---|---|---|
| `histoire` | `/books/categories/history/` | 25 | 20 | 5 |
| `philosophie` | `/books/categories/philosophy/` | 25 | 20 | 5 |

Environ 3,8 millions de mots bruts au total (histoire : 2,1 millions ; philosophie : 1,6 million), pour 35 auteurs distincts. Chaque livre est décrit par : identifiant Safahat, titre, auteur,
thème, URL source, nombre de chapitres et nombre de mots (`data/metadata/student_2_books.csv`).
Vérifications faites : aucun champ manquant, aucun doublon (id, URL, titre, texte), aucun livre dans deux thèmes.

## Protocole expérimental

* **Prétraitement** : normalisation Unicode, suppression des diacritiques et du tatweel, normalisation
  des variantes de l'alef (`أ إ آ` → `ا`) et de `ى` → `ي`, suppression de tout ce qui n'est pas une lettre arabe
  (chiffres, ponctuation, mots latins), suppression des mots outils (liste interne d'environ 180 mots).
  La normalisation `ة` → `ه` est disponible mais désactivée.
* **Découpage** : 80 % / 20 % **par livre**, stratifié par thème, `random_state = 42`
  (40 livres d'entraînement, 10 de test), décidé avant toute vectorisation.
* **TF-IDF** : `TfidfVectorizer`, unigrammes, `min_df = 2`, `max_df = 0.9`, `sublinear_tf = True`, norme L2.
  Le vocabulaire (79 877 termes) et les IDF sont appris **sur le train uniquement** (`Pipeline` scikit-learn).
* **Classifieurs** (`random_state = 42`) :

| Modèle | Réglage |
|---|---|
| SVM | `LinearSVC`, C = 1 |
| Arbre de décision | `DecisionTreeClassifier`, profondeur libre |
| Forêt aléatoire | 200 arbres |
| KNN | k = 5, distance cosinus |
| Régression logistique | C = 10, 1000 itérations maximum |

* **Métriques** : accuracy, précision, rappel et F1 (macro et weighted), temps d'entraînement et de prédiction, matrice de confusion.
* **Validation croisée** : 5 plis stratifiés par thème et groupés par livre, répétée 5 fois (25 évaluations par modèle).
  Le TF-IDF est ré-appris dans chaque pli sur le sous-train seulement.

## Résultats

Résultats obtenus avec Python 3.13 et scikit-learn 1.9.1 (seed 42). Les tableaux complets sont dans `results/tables/`.

**Validation croisée 5 plis × 5 répétitions** (résultat à privilégier : les 50 livres sont tous testés)

| Modèle | Accuracy | F1 macro | Précision macro | Rappel macro |
|---|---|---|---|---|
| SVM | 0,960 ± 0,050 | 0,960 ± 0,050 | 0,967 | 0,960 |
| Régression logistique | 0,960 ± 0,050 | 0,960 ± 0,051 | 0,967 | 0,960 |
| KNN | 0,944 ± 0,065 | 0,944 ± 0,065 | 0,951 | 0,944 |
| Forêt aléatoire | 0,932 ± 0,063 | 0,931 ± 0,063 | 0,941 | 0,932 |
| Arbre de décision | 0,788 ± 0,151 | 0,783 ± 0,154 | 0,809 | 0,788 |

(moyenne ± écart-type sur les 25 plis ; les plis se chevauchent entre répétitions, l'écart-type est donc indicatif.)

![Comparaison des 5 classifieurs (validation croisée)](results/figures/student_2_tfidf_comparison_metrics_cv.png)

![Matrices de confusion (validation croisée)](results/figures/student_2_tfidf_confusion_matrices_cv.png)

**Découpage train/test (10 livres de test)**

| Modèle | Accuracy | IC à 95 % |
|---|---|---|
| SVM, forêt aléatoire, KNN, régression logistique | 1,00 | [0,72 ; 1,00] |
| Arbre de décision | 0,80 | [0,49 ; 0,94] |

Avec seulement 10 livres de test, une erreur coûte 10 points : **ces chiffres ne permettent pas de classer
les modèles** (voir les intervalles de confiance). Le détail par modèle est dans
`results/tables/student_2_tfidf_results.csv` et les figures `student_2_tfidf_comparison_metrics.png`
et `student_2_tfidf_confusion_matrices.png`.

**Lecture prudente.** Histoire contre philosophie est une tâche presque séparable : les termes les plus
influents du SVM sont des mots de thème (الفلسفة, كانط, الفيلسوف pour la philosophie ; مصر, النيل, بابل pour l'histoire).
SVM et régression logistique sont en tête, et l'arbre de décision est nettement moins bon. Les contrôles réalisés
(détail dans [`docs/protocole_et_audit.md`](docs/protocole_et_audit.md)) n'ont montré aucune fuite de données.
Deux livres étiquetés « histoire » par Safahat sont mal classés par tous les modèles à chaque répétition
(`التراث والثورة`, `العلم والحضارة`) : l'étiquette vient de la catégorie du site, pas du contenu.

Les colonnes de temps de `results.csv` dépendent de la machine : relancer l'évaluation pour obtenir les vôtres.

## État d'avancement

| | Élément |
|---|---|
| Terminé | Collecte de 2 thèmes × 25 livres, métadonnées, prétraitement, TF-IDF (avec vérification de la formule), évaluation des 5 classifieurs (train/test, validation croisée, contrôles) |
| En cours | Relecture et interprétation des résultats pour le rapport ; accord de l'enseignant sur la remise du corpus |
| Restant | Interface (consultation du corpus, visualisation des résultats), harmonisation avec les représentations des autres étudiants, comparaison finale, rapport PDF |

## Limites

* Corpus petit (50 livres) : variabilité importante, résultats à ne pas généraliser.
* Chaque livre est un document entier ; `--chunk-size` permet de le découper en morceaux (qui gardent le split de leur livre).
* Plusieurs livres partagent le même auteur (5 livres sur 10 du test ont un auteur présent dans le train) ; un test ponctuel avec le SVM, en groupant les plis par auteur, donne le même niveau de résultat (0,96), donc l'effet semble faible.
* Pas de racinisation : les mots collés à un préfixe (`والسيادة`) comptent comme des termes distincts.

## Droits sur les données

Les textes appartiennent à la Fondation Hindawi et à leurs auteurs. La FAQ de Safahat autorise un usage
personnel et non commercial, et interdit de revendre ou de republier les livres. Ce dépôt ne publie donc
**pas** les textes, seulement les métadonnées et le code qui permet de les collecter à nouveau.
Voir [`data/README.md`](data/README.md).

## Références

* T. Sabri, O. El Beggar, M. Kissi, *Comparative study of Arabic text classification using feature vectorization methods*, Procedia Computer Science 198 (2022) 269-275.
* Fondation Hindawi, <https://www.safahat.org> (source des livres).
* F. Pedregosa et al., *Scikit-learn: Machine Learning in Python*, JMLR 12 (2011).
