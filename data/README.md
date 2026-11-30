# Données

## Contenu du dossier

| Chemin | Contenu | Sur GitHub ? |
|---|---|---|
| `metadata/student_2_books.csv` | Liste des 50 livres (25 `histoire`, 25 `philosophie`) | Oui |
| `raw/student_2_books.jsonl` | Livres collectés : métadonnées et texte complet | Non |
| `processed/student_2_preprocessed.jsonl` | Textes nettoyés, tokens, colonne `split` (train/test) | Non |
| `processed/tfidf/` | Matrices TF-IDF, vectoriseur, vocabulaire | Non |

## Pourquoi les textes ne sont pas sur GitHub

Les livres viennent de la Fondation Hindawi ([safahat.org](https://www.safahat.org)). Sa [FAQ](https://www.safahat.org/faqs/) dit que les livres sont gratuits pour un usage personnel seulement, et qu'il est interdit de les vendre ou de les republier. On ne met donc sur GitHub que :

* les métadonnées (id, titre, auteur, thème, URL, nombre de mots) ;
* le code qui permet de refaire la collecte.

`raw/` et `processed/` sont ignorés par `.gitignore`. Pour le rendu, il faudra voir avec l'enseignant comment lui remettre le corpus.

## Colonnes de `metadata/student_2_books.csv`

| Colonne | Description |
|---|---|
| `id` | Identifiant Safahat du livre (fin de l'URL : `/books/<id>/`) |
| `title` | Titre |
| `author` | Auteur |
| `theme` | `histoire` ou `philosophie` (catégorie du livre sur Safahat) |
| `url` | URL de la page du livre |
| `student_id` | `student_2` |
| `n_chapters` | Nombre de chapitres collectés |
| `n_words` | Nombre de mots du texte brut (séparés par des espaces) |

Les deux catégories sont `https://www.safahat.org/books/categories/history/` et `https://www.safahat.org/books/categories/philosophy/`.

## Reconstruire le corpus

Depuis la racine du dépôt (installation dans le `README.md` principal) :

```bash
python -m src.scraping.scraper_safahat --limit 25 --contact ton.email@univ
python -m src.scraping.export_metadata
python -m src.preprocessing.preprocess_arabic
```

Le scraper parcourt les pages des deux catégories dans l'ordre du site et garde les 25 premiers livres de chaque thème. Si le site ajoute ou retire des livres, la sélection peut changer : `metadata/student_2_books.csv` reste la liste des 50 livres utilisés ici.

## Vérifications faites sur le corpus

* Aucun champ vide (id, titre, auteur, thème, URL) et aucun doublon d'id, d'URL, de titre ou de texte.
* Aucun livre présent dans les deux thèmes.
* Deux livres classés « histoire » par Safahat sont mal classés par tous les modèles (`results/tables/student_2_tfidf_hard_documents.csv`). L'étiquette vient de la catégorie du site, pas d'un jugement sur le contenu.
