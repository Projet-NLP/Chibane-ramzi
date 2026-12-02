# Données

| Chemin | Contenu | Sur GitHub |
|---|---|---|
| `metadata/student_2_books.csv` | liste des 50 livres (25 histoire, 25 philosophie) | oui |
| `raw/student_2_books.jsonl` | livres collectés, avec le texte complet | non |
| `processed/student_2_preprocessed.jsonl` | tokens, texte nettoyé, colonne `split` (train/test) | non |
| `processed/tfidf/` | matrices TF-IDF, vocabulaire, IDF | non |

## Pourquoi les textes ne sont pas sur GitHub

Les livres viennent de [safahat.org](https://www.safahat.org) (Fondation Hindawi). D'après leur [FAQ](https://www.safahat.org/faqs/), ils sont gratuits pour un usage personnel et il est interdit de les vendre ou de les republier. On met donc seulement la liste des livres et le code pour les récupérer. `raw/` et `processed/` sont dans le `.gitignore`.

Pour le rendu, il faudra voir avec l'enseignant comment lui donner le corpus.

## Colonnes de `student_2_books.csv`

| Colonne | Description |
|---|---|
| `id` | id du livre sur Safahat (fin de l'URL) |
| `title` | titre |
| `author` | auteur |
| `theme` | `histoire` ou `philosophie` (catégorie du livre sur Safahat) |
| `url` | page du livre |
| `student_id` | `student_2` |
| `n_chapters` | nombre de chapitres collectés |
| `n_words` | nombre de mots du texte brut |

Le fichier n'a ni champ vide ni doublon (id, url, titre).

## Refaire le corpus

Depuis la racine du dépôt :

```bash
python -m src.scraping.scraper_safahat --limit 25 --contact ton.email@univ
python -m src.scraping.export_metadata
python -m src.preprocessing.preprocess_arabic
```

Le scraper garde les 25 premiers livres de chaque catégorie, dans l'ordre du site. Si le site change, la sélection peut changer : `student_2_books.csv` reste la liste des 50 livres utilisés.
