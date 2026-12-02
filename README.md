# Classification thématique de livres arabes (Étudiant 2)

Ma partie du mini-projet de NLP (M2 HPC) : collecter des livres de [safahat.org](https://www.safahat.org) sur deux thèmes (histoire et philosophie), les représenter avec TF-IDF (écrit à la main, formules du TP7) et comparer les 5 classifieurs de l'article de Sabri et al. (2022).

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
│   ├── preprocessing/preprocess_arabic.py   nettoyage, tokens, stopwords, stemming, découpage train/test
│   ├── vectorization/vectorize_tfidf.py     TF-IDF écrit à la main
│   └── evaluation/evaluate_tfidf.py         5 classifieurs, métriques, graphiques
└── results/
    ├── tables/                         résultats (CSV et JSON)
    └── figures/                        graphiques (PNG)
```

Les dossiers `data/raw/` et `data/processed/` sont créés en local par les scripts (textes des livres, textes nettoyés, matrices TF-IDF). Ils ne sont pas sur GitHub, voir [Droits sur les données](#droits-sur-les-données).

## Installation

Testé avec Python 3.12 et scikit-learn 1.6.0.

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

Écrit `data/processed/student_2_preprocessed.jsonl` : une ligne par livre, avec le texte nettoyé (`text_clean`), les `tokens`, un `status` (`ok`, `too_short` ou `empty`) et le `split` (train ou test). Au premier lancement, NLTK télécharge sa liste de stopwords (connexion nécessaire).

**3. TF-IDF**

```bash
python -m src.vectorization.vectorize_tfidf
```

Affiche la taille du vocabulaire (11 481 termes), les termes les plus représentatifs de chaque thème et un petit exemple calculé à la main. Écrit les matrices et le vocabulaire dans `data/processed/tfidf/`.

**4. Évaluation**

```bash
python -m src.evaluation.evaluate_tfidf
```

Entraîne les 5 classifieurs et écrit les tableaux dans `results/tables/` et les graphiques dans `results/figures/`.

Il n'y a pas d'options en ligne de commande : les réglages sont des variables en haut de chaque fichier (stopwords, stemming, `MIN_DF`, `MAX_DF`, `NORMALISER`, `N_PLIS`...).

## Corpus

| Thème | Catégorie Safahat | Livres | Train | Test |
|---|---|---|---|---|
| `histoire` | `/books/categories/history/` | 25 | 20 | 5 |
| `philosophie` | `/books/categories/philosophy/` | 25 | 20 | 5 |

Soit environ 3,8 millions de mots (texte brut) et 35 auteurs différents. Pour chaque livre, `data/metadata/student_2_books.csv` donne : id Safahat, titre, auteur, thème, URL, nombre de chapitres, nombre de mots. Il n'y a ni champ vide, ni doublon, ni livre présent dans les deux thèmes.

## Méthode

Le code suit les méthodes vues en TP : `re.sub` (TP1), `RegexpTokenizer`, stopwords et stemming de NLTK (TP2), découpage train/test par tranches de liste (TP6), TF-IDF et cosinus écrits à la main (TP7). Seuls les 5 classifieurs viennent de scikit-learn.

**Prétraitement.** On supprime les diacritiques et le tatweel, on unifie les formes de alef (`أ إ آ ٱ` → `ا`) et `ى` → `ي`. Les tokens sont les suites de lettres arabes (`RegexpTokenizer`), ce qui retire chiffres, ponctuation et mots latins. On retire les tokens d'une seule lettre, puis les stopwords (notre liste d'environ 180 mots plus `stopwords.words('arabic')` de NLTK), puis on applique le `ISRIStemmer` de NLTK. `ة` → `ه` et `ؤ ئ` → `و ي` existent en option mais ne sont pas activés.

**Découpage.** 80 % / 20 % par livre, stratifié par thème, graine 42 : 40 livres pour l'entraînement, 10 pour le test. Il est fait avant la vectorisation.

**TF-IDF** (formules du TP7) :

* `TF(t, d) = n(t,d) / n(d)`
* `IDF(t) = log(N / (n(t) + 1))`
* `TF-IDF(t, d) = TF(t, d) × IDF(t)`

où `n(t,d)` est le nombre d'occurrences de `t` dans `d`, `n(d)` le nombre de mots de `d`, `N` le nombre de documents et `n(t)` le nombre de documents qui contiennent `t`. Le vocabulaire (par ordre alphabétique) et l'IDF sont calculés sur le train seulement. On garde les mots présents dans au moins 2 documents (`MIN_DF = 2`) et dans au plus 90 % d'entre eux (`MAX_DF = 0.9`), ce qui garde l'IDF positif. Le test utilise le vocabulaire et l'IDF du train ; ses mots inconnus sont ignorés.

Ensuite chaque vecteur est divisé par sa norme `||A||` (`NORMALISER = True`). Cette étape ne fait pas partie de la formule TF-IDF du TP7 : on l'a ajoutée parce que sans elle SVM et régression logistique classent mal (voir plus bas).

**Classifieurs** (scikit-learn, `random_state = 42`) :

| Modèle | Réglage |
|---|---|
| SVM | `LinearSVC`, C = 1 |
| Arbre de décision | `DecisionTreeClassifier`, profondeur libre |
| Forêt aléatoire | 200 arbres |
| KNN | k = 5, distance cosinus |
| Régression logistique | C = 10, 1000 itérations max |

**Évaluation.** Accuracy, matrice de confusion, précision, rappel et F1 (moyennes macro et weighted) sont calculés à la main, ainsi que le temps d'entraînement et de prédiction. Dix livres de test, c'est peu : on ajoute donc une validation croisée simple à 5 plis. Chaque livre est testé une fois, les deux thèmes sont répartis régulièrement entre les plis, et le TF-IDF est recalculé dans chaque pli avec les livres d'entraînement seulement.

## Résultats

Obtenus avec `NORMALISER = True`, stemming ISRI, Python 3.12 et scikit-learn 1.6.0. Tous les tableaux sont dans `results/tables/`.

**Validation croisée (5 plis), moyenne ± écart-type sur les plis**

| Modèle | Accuracy | F1 macro | Précision macro | Rappel macro |
|---|---|---|---|---|
| SVM | 0,940 ± 0,089 | 0,940 ± 0,090 | 0,943 | 0,940 |
| Régression logistique | 0,940 ± 0,089 | 0,940 ± 0,090 | 0,943 | 0,940 |
| Arbre de décision | 0,940 ± 0,055 | 0,939 ± 0,055 | 0,950 | 0,940 |
| KNN | 0,900 ± 0,071 | 0,898 ± 0,074 | 0,921 | 0,900 |
| Forêt aléatoire | 0,880 ± 0,110 | 0,879 ± 0,111 | 0,892 | 0,880 |

![Comparaison des 5 classifieurs (validation croisée)](results/figures/student_2_tfidf_comparison_metrics_cv.png)

![Matrices de confusion (validation croisée)](results/figures/student_2_tfidf_confusion_matrices_cv.png)

**Découpage train/test (10 livres de test)** : les 5 modèles ont 1,00 d'accuracy, de précision, de rappel et de F1. Les détails (temps compris) sont dans `results/tables/student_2_tfidf_results.csv`, les graphiques dans `results/figures/student_2_tfidf_comparison_metrics.png` et `student_2_tfidf_confusion_matrices.png`.

**Ce qu'on peut en dire**

* Avec 10 livres de test, une erreur coûte 10 points : les 100 % ne permettent pas de classer les modèles entre eux. La validation croisée (50 livres testés, chacun une fois) est plus fiable.
* En validation croisée, les 5 modèles sont entre 0,88 et 0,94. Avec 5 plis de 10 livres, ces écarts sont petits par rapport aux écarts-types : on ne peut pas dire qu'un modèle est meilleur qu'un autre.
* Les termes les plus importants du SVM sont surtout des mots de thème, mais le stemming les déforme (par exemple `كنط`, `دولوز`, `رسطو` pour la philosophie ; `مصر`, `طهطاو`, `كومو` pour l'histoire). Ils sont dans `results/tables/student_2_tfidf_top_terms_svm.json`.
* Les temps dépendent de la machine : ceux des tableaux sont indicatifs.

**Pourquoi `NORMALISER = True`.** La formule du TP7 ne normalise pas les vecteurs et ses valeurs sont très petites. Avec `NORMALISER = False` (TF-IDF du TP7 seul), SVM et régression logistique donnent 0,62 en validation croisée et 0,60 sur le test, alors que l'arbre et la forêt donnent 0,94 en validation croisée et 1,00 sur le test, et KNN 0,90 et 1,00. Sur le test, ces deux modèles répondent presque toujours « philosophie ». Avec les vecteurs divisés par leur norme, ils passent à 0,94 en validation croisée.

## Limites

* Corpus petit (50 livres) et seulement 2 thèmes : les résultats ne se généralisent pas forcément à d'autres thèmes.
* Un livre = un seul document : peu d'exemples d'entraînement (40).
* Plusieurs livres ont le même auteur, donc des livres de test peuvent avoir un auteur déjà présent dans le train (à vérifier avec `data/metadata/student_2_books.csv`). Cela peut aider les modèles.
* Le `ISRIStemmer` cherche des racines : il peut réunir des mots de sens différents et déformer les noms propres (par exemple `كانط` devient `كنط`). On peut le désactiver avec `UTILISER_STEMMING = False` dans `preprocess_arabic.py` ; nous n'avons pas comparé les résultats sans stemming.
* La normalisation Unicode (NFKC) n'est pas faite, car elle ne fait pas partie des TP. Environ 1 700 caractères de formes de présentation arabes (par exemple `ﺑ`) du corpus ne sont donc pas reconnus comme lettres.

## Où on en est

Fait : collecte des 2 thèmes (25 livres chacun), prétraitement, TF-IDF écrit à la main, entraînement et évaluation des 5 classifieurs, graphiques.

À faire : l'interface (pas encore dans ce dépôt) ; la comparaison avec les représentations des autres étudiants ; le rapport ; voir avec l'enseignant comment lui remettre le corpus.

## Droits sur les données

La FAQ de Safahat interdit de vendre ou de republier les livres : ils sont gratuits pour un usage personnel seulement ([FAQ](https://www.safahat.org/faqs/)). Les textes ne sont donc pas dans ce dépôt, seulement la liste des livres et le code pour les récupérer. Plus de détails dans [`data/README.md`](data/README.md).

## Références

* T. Sabri, O. El Beggar, M. Kissi, *Comparative study of Arabic text classification using feature vectorization methods*, Procedia Computer Science 198 (2022) 269-275.
* Fondation Hindawi, <https://www.safahat.org> (source des livres).
* F. Pedregosa et al., *Scikit-learn: Machine Learning in Python*, JMLR 12 (2011) : les 5 classifieurs.
* S. Bird, E. Klein, E. Loper, *Natural Language Processing with Python* (NLTK).
