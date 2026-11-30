# Classification thématique de livres arabes (Étudiant 2)

Ma partie du mini-projet de NLP (M2 HPC) : collecter des livres de [safahat.org](https://www.safahat.org) sur deux thèmes (histoire et philosophie), les représenter avec TF-IDF et comparer les 5 classifieurs de l'article de Sabri et al. (2022).

## Organisation du dépôt

```
.
├── README.md
├── requirements.txt
├── data/
│   ├── README.md                       description du corpus
│   └── metadata/student_2_books.csv    liste des 50 livres (sans le texte)
├── src/
│   ├── scraping/
│   │   ├── scraper_safahat.py          collecte des livres
│   │   └── export_metadata.py          écrit data/metadata/student_2_books.csv
│   ├── preprocessing/preprocess_arabic.py   nettoyage du texte, tokens, découpage train/test
│   ├── vectorization/vectorize_tfidf.py     TF-IDF
│   └── evaluation/evaluate_tfidf.py         entraînement et évaluation des 5 classifieurs
├── results/
│   ├── tables/                         résultats (CSV et JSON)
│   └── figures/                        graphiques (PNG)
└── docs/protocole_et_audit.md          protocole d'évaluation et vérifications
```

Les dossiers `data/raw/` et `data/processed/` sont créés en local par les scripts (textes des livres, textes nettoyés, matrices TF-IDF). Ils ne sont pas sur GitHub, voir [Droits sur les données](#droits-sur-les-données).

## Installation

Testé avec Python 3.13 et scikit-learn 1.9.1.

```bash
git clone https://github.com/Projet-NLP/Chibane-ramzi.git
cd Chibane-ramzi
python -m venv .venv
.venv\Scripts\activate          # sous Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt
```

## Lancer le code

Toutes les commandes se lancent depuis la racine du dépôt.

**1. Collecte**

```bash
python -m src.scraping.scraper_safahat --limit 2     # test : 2 livres par thème
python -m src.scraping.scraper_safahat --limit 25    # collecte complète
python -m src.scraping.export_metadata               # écrit data/metadata/student_2_books.csv
```

Le script écrit les livres un par un dans `data/raw/student_2_books.jsonl`. Il récupère le texte chapitre par chapitre, donc c'est long. S'il s'arrête, on relance la même commande et il reprend où il en était. Il vérifie `robots.txt` et attend 1,5 à 3,5 secondes entre deux requêtes.

Options : `--contact ton.email@univ` (ajoute ton e-mail au User-Agent), `--inspect <URL>` (affiche la structure d'une page, utile si le site change).

**2. Prétraitement**

```bash
python -m src.preprocessing.preprocess_arabic
```

Écrit `data/processed/student_2_preprocessed.jsonl` : le texte brut (`text_raw`), le texte nettoyé (`text_clean`), les `tokens`, un `status` (`ok`, `too_short` ou `empty`) et le `split` (train ou test).
Options utiles : `--normalize-ta-marbuta`, `--no-stopwords`, `--custom-stopwords fichier.txt`, `--min-tokens`, `--chunk-size` (voir `--help` pour les autres).

**3. TF-IDF**

```bash
python -m src.vectorization.vectorize_tfidf --check-explicit
```

Écrit les matrices dans `data/processed/tfidf/`. Options : `--ngram-max`, `--max-features`, `--min-df`, `--max-df`.
`--check-explicit` compare un calcul TF-IDF écrit à la main avec celui de scikit-learn (écart d'environ 1e-15 dans les résultats du dépôt).

**4. Évaluation**

```bash
python -m src.evaluation.evaluate_tfidf
```

Écrit les tableaux dans `results/tables/` et les graphiques dans `results/figures/` (quelques minutes). Pour faire seulement le découpage train/test : `--no-cv --sanity-shuffles 0`.

## Corpus

| Thème | Catégorie Safahat | Livres | Train | Test |
|---|---|---|---|---|
| `histoire` | `/books/categories/history/` | 25 | 20 | 5 |
| `philosophie` | `/books/categories/philosophy/` | 25 | 20 | 5 |

Soit environ 3,8 millions de mots (texte brut) et 35 auteurs différents. Pour chaque livre, `data/metadata/student_2_books.csv` donne : id Safahat, titre, auteur, thème, URL, nombre de chapitres, nombre de mots. Il n'y a ni champ vide, ni doublon, ni livre présent dans les deux thèmes.

## Méthode

**Prétraitement.** Normalisation Unicode, suppression des diacritiques et du tatweel, `أ إ آ ٱ` → `ا`, `ى` → `ي`, on ne garde que les lettres arabes (chiffres, ponctuation et mots latins sont supprimés), puis on retire les stopwords (liste interne d'environ 180 mots) et les tokens d'une seule lettre. `ة` → `ه` existe en option mais n'est pas activé.

**Découpage.** 80 % / 20 % par livre, stratifié par thème, `random_state = 42` : 40 livres pour l'entraînement, 10 pour le test. Il est fait avant la vectorisation.

**TF-IDF.** `TfidfVectorizer` de scikit-learn : unigrammes, `min_df = 2`, `max_df = 0.9`, `sublinear_tf = True`, norme L2. Le vocabulaire (79 877 termes) et les IDF sont calculés sur le train seulement, dans un `Pipeline`.

**Classifieurs** (`random_state = 42`) :

| Modèle | Réglage |
|---|---|
| SVM | `LinearSVC`, C = 1 |
| Arbre de décision | `DecisionTreeClassifier`, profondeur libre |
| Forêt aléatoire | 200 arbres |
| KNN | k = 5, distance cosinus |
| Régression logistique | C = 10, 1000 itérations max |

**Évaluation.** Accuracy, précision, rappel et F1 (macro et weighted), temps d'entraînement et de prédiction, matrice de confusion. Dix livres de test, c'est peu : on ajoute donc une validation croisée à 5 plis, répétée 5 fois, stratifiée par thème et groupée par livre (le TF-IDF est recalculé dans chaque pli). On fait aussi un contrôle avec des étiquettes mélangées : si le score restait élevé, ce serait le signe d'une fuite de données. Le détail est dans [`docs/protocole_et_audit.md`](docs/protocole_et_audit.md).

## Résultats

Obtenus avec Python 3.13 et scikit-learn 1.9.1. Tous les tableaux sont dans `results/tables/`.

**Validation croisée (5 plis × 5 répétitions), moyenne ± écart-type sur les 25 plis**

| Modèle | Accuracy | F1 macro | Précision macro | Rappel macro |
|---|---|---|---|---|
| SVM | 0,960 ± 0,050 | 0,960 ± 0,050 | 0,967 | 0,960 |
| Régression logistique | 0,960 ± 0,050 | 0,960 ± 0,051 | 0,967 | 0,960 |
| KNN | 0,944 ± 0,065 | 0,944 ± 0,065 | 0,951 | 0,944 |
| Forêt aléatoire | 0,932 ± 0,063 | 0,931 ± 0,063 | 0,941 | 0,932 |
| Arbre de décision | 0,788 ± 0,151 | 0,783 ± 0,154 | 0,809 | 0,788 |

Les plis de deux répétitions se recouvrent, donc l'écart-type n'est qu'indicatif.

![Comparaison des 5 classifieurs (validation croisée)](results/figures/student_2_tfidf_comparison_metrics_cv.png)

![Matrices de confusion (validation croisée)](results/figures/student_2_tfidf_confusion_matrices_cv.png)

**Découpage train/test (10 livres de test)**

| Modèle | Accuracy | Intervalle à 95 % |
|---|---|---|
| SVM, forêt aléatoire, KNN, régression logistique | 1,00 | [0,72 ; 1,00] |
| Arbre de décision | 0,80 | [0,49 ; 0,94] |

Les autres métriques sont dans `results/tables/student_2_tfidf_results.csv`, les graphiques correspondants dans `results/figures/student_2_tfidf_comparison_metrics.png` et `student_2_tfidf_confusion_matrices.png`.

**Ce qu'on peut en dire**

* Avec 10 livres de test, une erreur coûte 10 points. Les 100 % ne permettent donc pas de classer les modèles entre eux ; la validation croisée est plus fiable.
* Histoire contre philosophie semble assez facile : les termes les plus importants du SVM sont des mots de thème (par exemple الفلسفة, كانط, الفيلسوف pour la philosophie, مصر, النيل, بابل pour l'histoire). Ils sont dans `results/tables/student_2_tfidf_top_terms_svm.json`.
* SVM et régression logistique sont devant, l'arbre de décision est nettement moins bon.
* Avec des étiquettes mélangées, les scores tombent autour du hasard (0,38 à 0,53) : on n'a pas trouvé de fuite de données.
* Deux livres classés « histoire » par Safahat (`التراث والثورة` et `العلم والحضارة`) sont mal classés par les 5 modèles à toutes les répétitions (`results/tables/student_2_tfidf_hard_documents.csv`).

Les temps d'exécution dépendent de la machine : ceux des tableaux sont seulement indicatifs.

## Limites

* Corpus petit (50 livres) et seulement 2 thèmes : les résultats ne se généralisent pas forcément à d'autres thèmes.
* Un livre = un document. L'option `--chunk-size` du prétraitement permet de le couper en morceaux (qui restent du même côté train/test que leur livre), mais ce n'est pas ce qui est utilisé pour les résultats ci-dessus.
* Plusieurs livres ont le même auteur : 5 des 10 livres de test ont un auteur qui apparaît aussi dans le train (`results/tables/student_2_tfidf_audit.json`).
* Pas de racinisation : un mot collé à un préfixe (par exemple `والسيادة`) compte comme un autre terme.

## Où on en est

Fait : collecte des 2 thèmes (25 livres chacun), prétraitement, TF-IDF, évaluation des 5 classifieurs.

À faire : l'interface (pas encore dans ce dépôt), la comparaison avec les représentations des autres étudiants, le rapport, et voir avec l'enseignant comment lui remettre le corpus.

## Droits sur les données

La FAQ de Safahat interdit de vendre ou de republier les livres : ils sont gratuits pour un usage personnel seulement ([FAQ](https://www.safahat.org/faqs/)). Les textes ne sont donc pas dans ce dépôt, seulement la liste des livres et le code pour les récupérer. Plus de détails dans [`data/README.md`](data/README.md).

## Références

* T. Sabri, O. El Beggar, M. Kissi, *Comparative study of Arabic text classification using feature vectorization methods*, Procedia Computer Science 198 (2022) 269-275.
* Fondation Hindawi, <https://www.safahat.org> (source des livres).
* F. Pedregosa et al., *Scikit-learn: Machine Learning in Python*, JMLR 12 (2011).
