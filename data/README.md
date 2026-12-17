# Données

| Chemin | Contenu | Sur GitHub |
|---|---|---|
| `raw/student_2_books.jsonl` | livres collectés (25 histoire, 25 philosophie), avec le texte complet | oui |
| `processed/student_2_preprocessed.jsonl` | tokens, texte nettoyé, colonne `split` (train/test) | oui |
| `processed/tfidf/` | matrices TF-IDF, vocabulaire, IDF | oui |

## Origine et conditions d'usage des textes

Les livres viennent de [safahat.org](https://www.safahat.org) (Fondation Hindawi). D'après leur [FAQ](https://www.safahat.org/faqs/), ils sont gratuits pour un usage personnel et il est interdit de les vendre ou de les republier. Les fichiers `raw/` et `processed/` sont inclus dans ce dépôt uniquement pour permettre à l'enseignant de vérifier et de reproduire le travail. Ils ne doivent pas être redistribués ni publiés. Ce dépôt doit rester privé.

## Refaire le corpus

Depuis la racine du dépôt :

```bash
python -m src.scraping.scraper_safahat --limit 25
python -m src.preprocessing.preprocess_arabic
```

Le scraper garde les 25 premiers livres de chaque catégorie, dans l'ordre du site. Si le site change, la sélection peut changer.
