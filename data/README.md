# Données

| Chemin | Contenu | Sur GitHub |
|---|---|---|
| `raw/student_2_books.jsonl` | 50 livres collectés (25 histoire, 25 philosophie), avec le texte complet | non |
| `processed/student_2_preprocessed.jsonl` | tokens, texte nettoyé, colonne `split` (train/test) | non |
| `processed/tfidf/` | matrices TF-IDF, vocabulaire, IDF | non |

Chaque livre du fichier `raw/` a : `id`, `title`, `author`, `theme`, `url`, `text`, `description`, `n_chapters`, `student_id`.

## Pourquoi les textes ne sont pas sur GitHub

Les livres viennent de [safahat.org](https://www.safahat.org) (Fondation Hindawi). D'après leur [FAQ](https://www.safahat.org/faqs/), ils sont gratuits pour un usage personnel et il est interdit de les vendre ou de les republier. On met donc seulement le code pour les récupérer. `raw/` et `processed/` sont dans le `.gitignore`.

Pour le rendu, il faudra voir avec l'enseignant comment lui donner le corpus.

## Refaire le corpus

Depuis la racine du dépôt :

```bash
python -m src.scraping.scraper_safahat --limit 25 --contact ton.email@univ
python -m src.preprocessing.preprocess_arabic
```

Le scraper garde les 25 premiers livres de chaque catégorie, dans l'ordre du site. Si le site change, la sélection peut changer.
