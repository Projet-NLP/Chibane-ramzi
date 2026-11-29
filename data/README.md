# Données

## Ce que contient ce dossier

| Chemin | Contenu | Versionné ? |
|---|---|---|
| `metadata/student_2_books.csv` | Index du corpus : 50 livres (25 `histoire`, 25 `philosophie`) | Oui |
| `raw/student_2_books.jsonl` | Corpus brut : métadonnées + texte complet des livres | **Non** |
| `processed/student_2_preprocessed.jsonl` | Textes nettoyés, tokens, colonne `split` (train/test) | **Non** |
| `processed/tfidf/` | Matrices TF-IDF, vectoriseur, vocabulaire | **Non** |

## Pourquoi les textes ne sont pas dans le dépôt

Les livres proviennent de la Fondation Hindawi (<https://www.safahat.org>). Sa FAQ précise que les
livres sont mis à disposition gratuitement **pour un usage personnel, non commercial**, et interdit de
les revendre ou de les republier ; ses conditions générales listent aussi la redistribution de contenu
parmi les usages interdits. Par prudence, le dépôt ne contient donc que :

* les **métadonnées** (identifiant, titre, auteur, thème, URL source, nombre de mots) ;
* le **code de collecte** qui permet de reconstruire le corpus à l'identique.

Les fichiers volumineux (`raw/`, `processed/`) sont exclus par `.gitignore`. Le corpus complet peut
être remis séparément à l'enseignant si besoin.

## Format de `metadata/student_2_books.csv`

| Colonne | Description |
|---|---|
| `id` | Identifiant du livre sur Safahat (fin de l'URL : `/books/<id>/`) |
| `title` | Titre |
| `author` | Auteur |
| `theme` | Thème, d'après la catégorie Safahat : `histoire` ou `philosophie` |
| `url` | URL de la page du livre |
| `student_id` | `student_2` |
| `n_chapters` | Nombre de chapitres collectés |
| `n_words` | Nombre de mots du texte brut (séparés par des espaces) |

Les thèmes correspondent aux catégories du site :
`https://www.safahat.org/books/categories/history/` et `https://www.safahat.org/books/categories/philosophy/`.

## Reconstruire le corpus

Depuis la racine du dépôt (voir le `README.md` principal pour l'installation) :

```bash
python -m src.scraping.scraper_safahat --limit 25 --contact ton.email@univ   # collecte (1 à 2 h)
python -m src.scraping.export_metadata                                       # régénère metadata/
python -m src.preprocessing.preprocess_arabic                                # nettoyage + split train/test
```

La collecte parcourt les pages des deux catégories dans l'ordre d'affichage du site et garde les
25 premiers livres de chaque thème. Si le site ajoute ou retire des livres, la sélection peut
changer : `metadata/student_2_books.csv` reste la référence des 50 livres utilisés ici.

## Qualité vérifiée

* Aucun champ manquant (id, titre, auteur, thème, URL), aucun doublon d'id, d'URL, de titre ou de texte.
* Aucun livre présent dans les deux thèmes.
* Deux livres étiquetés « histoire » par le site sont systématiquement classés « philosophie » par tous
  les modèles (`results/tables/student_2_tfidf_hard_documents.csv`) : l'étiquette vient de la catégorie
  Safahat, pas d'un jugement sur le contenu.
