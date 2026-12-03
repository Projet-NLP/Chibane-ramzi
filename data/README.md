# Données

| Fichier | Contenu | GitHub |
|---|---|---|
<<<<<<< HEAD
| `raw/student_2_books.jsonl` | 50 livres collectés (25 histoire, 25 philosophie), avec le texte complet | non |
| `processed/student_2_preprocessed.jsonl` | tokens, texte nettoyé, colonne `split` (train/test) | non |
| `processed/tfidf/` | matrices TF-IDF, vocabulaire, IDF | non |

Chaque livre du fichier `raw/` a : `id`, `title`, `author`, `theme`, `url`, `text`, `description`, `n_chapters`, `student_id`.

## Pourquoi les textes ne sont pas sur GitHub

Les livres viennent de [safahat.org](https://www.safahat.org) (Fondation Hindawi). D'après leur [FAQ](https://www.safahat.org/faqs/), ils sont gratuits pour un usage personnel et il est interdit de les vendre ou de les republier. On met donc seulement le code pour les récupérer. `raw/` et `processed/` sont dans le `.gitignore`.
=======
| `metadata/student_2_books.csv` | Liste des 50 livres | Oui |
| `raw/student_2_books.jsonl` | Textes complets | Non |
| `processed/student_2_preprocessed.jsonl` | Textes nettoyés, tokens, train/test | Non |
| `processed/tfidf/` | Matrices TF-IDF, vocabulaire, IDF | Non |

## Pourquoi les textes ne sont pas sur GitHub ?

Les livres viennent de [Safahat](https://www.safahat.org). Ils sont gratuits pour un usage personnel, mais leur republication est interdite.
>>>>>>> bfcb609803da77c7a09e656ec0b7c02e3d5a67b8

Seuls la liste des livres et le code sont partagés. Les dossiers `raw/` et `processed/` sont ignorés par Git.

<<<<<<< HEAD
=======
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

>>>>>>> bfcb609803da77c7a09e656ec0b7c02e3d5a67b8
## Refaire le corpus

Depuis la racine du projet :

```bash
python -m src.scraping.scraper_safahat --limit 25 --contact ton.email@univ
python -m src.preprocessing.preprocess_arabic
<<<<<<< HEAD
```

Le scraper garde les 25 premiers livres de chaque catégorie, dans l'ordre du site. Si le site change, la sélection peut changer.
=======
>>>>>>> bfcb609803da77c7a09e656ec0b7c02e3d5a67b8
