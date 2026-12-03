# Données

| Fichier | Contenu | GitHub |
|---|---|---|
| `metadata/student_2_books.csv` | Liste des 50 livres | Oui |
| `raw/student_2_books.jsonl` | Textes complets | Non |
| `processed/student_2_preprocessed.jsonl` | Textes nettoyés, tokens, train/test | Non |
| `processed/tfidf/` | Matrices TF-IDF, vocabulaire, IDF | Non |

## Pourquoi les textes ne sont pas sur GitHub ?

Les livres viennent de [Safahat](https://www.safahat.org). Ils sont gratuits pour un usage personnel, mais leur republication est interdite.

Seuls la liste des livres et le code sont partagés. Les dossiers `raw/` et `processed/` sont ignorés par Git.

Pour le rendu, voir avec l'enseignant comment fournir le corpus.

## Colonnes du CSV

| Colonne | Description |
|---|---|
| `id` | ID du livre |
| `title` | Titre |
| `author` | Auteur |
| `theme` | Histoire ou philosophie |
| `url` | Lien du livre |
| `student_id` | `student_2` |
| `n_chapters` | Nombre de chapitres |
| `n_words` | Nombre de mots |

Aucune valeur vide ni doublon (ID, URL, titre).

## Refaire le corpus

Depuis la racine du projet :

```bash
python -m src.scraping.scraper_safahat --limit 25 --contact ton.email@univ
python -m src.preprocessing.preprocess_arabic
