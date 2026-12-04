# Classification de livres arabes avec NLP

Mini-projet de NLP – Master 2 HPC  
**Étudiant 2**

## Description

Ce projet consiste à classer automatiquement des livres arabes selon leur thème.

Ma partie consiste à :
- Collecter 25 livres d'histoire et 25 livres de philosophie depuis [Safahat](https://www.safahat.org).
- Nettoyer et préparer les textes arabes.
- Transformer les textes en vecteurs TF-IDF.
- Entraîner et comparer 5 classifieurs : SVM, Decision Tree, Random Forest, KNN et Logistic Regression.

## Installation

```bash
git clone https://github.com/Projet-NLP/Chibane-ramzi.git
cd Chibane-ramzi

python -m venv .venv
.venv\Scripts\activate

pip install -r requirements.txt
```

## Exécution

Lancer les commandes depuis la racine du projet.

### 1. Collecte des livres

```bash
python -m src.scraping.scraper_safahat --limit 25
```

### 2. Prétraitement

```bash
python -m src.preprocessing.preprocess_arabic
```

### 3. Vectorisation TF-IDF

```bash
python -m src.vectorization.vectorize_tfidf
```

### 4. Évaluation des classifieurs

```bash
python -m src.evaluation.evaluate_tfidf
```

## Résultats

Les résultats sont enregistrés dans le dossier `results/`.

Ils comprennent :
- Les scores des classifieurs.
- Les graphiques de comparaison.
- Les matrices de confusion.

Sur le jeu de test (16 livres), SVM, KNN et Logistic Regression ont 100 % d'Accuracy, Random Forest 94 % et Decision Tree 81 %.

En validation croisée (5 plis), l'Accuracy va de 82 % (Decision Tree) à 96 % (SVM, KNN et Logistic Regression).

## Organisation

- `data/` : corpus (non publié sur GitHub, voir `data/README.md`).
- `src/` : scripts de collecte, prétraitement, vectorisation et évaluation.
- `results/` : tableaux et graphiques.

## Référence

T. Sabri, O. El Beggar, M. Kissi, *Comparative study of Arabic text classification using feature vectorization methods*, 2022.

Liste de mots vides : [arabic-stop-words](https://github.com/mohataher/arabic-stop-words) (mohataher), complétée par celle de NLTK.
