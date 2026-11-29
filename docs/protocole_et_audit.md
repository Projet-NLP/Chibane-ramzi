# Protocole expérimental et contrôles de fiabilité (Étudiant 2, TF-IDF)

Ce document résume comment les résultats de `results/` ont été obtenus et vérifiés. Il sert de base à la
section « Protocole expérimental » du rapport. Les chiffres viennent de
`results/tables/student_2_tfidf_audit.json` et des autres tableaux de ce dossier.

## 1. Pourquoi cet audit

Une première évaluation avait donné 100 % pour quatre classifieurs sur 10 livres de test. Avant d'accepter
ces chiffres, nous avons vérifié qu'ils ne venaient pas d'une fuite de données ou d'un défaut du corpus.

## 2. Ce qui a été vérifié

| Contrôle | Résultat |
|---|---|
| Étiquettes et équilibre | 25 livres par thème (équilibre parfait), 20 / 5 en train / test pour chaque thème |
| Doublons | Aucun (id, URL, titre, texte identique) ; aucun livre dans deux thèmes |
| Séparation train / test | Découpage **par livre**, stratifié, `random_state = 42` ; aucun livre commun aux deux ensembles |
| TF-IDF appris sur le train seul | Oui : le vocabulaire (79 877 termes) et les IDF sont identiques à un ajustement refait sur le train seul ; avec le test, le vocabulaire aurait 91 292 termes |
| Mêmes données pour les 5 modèles | Oui : même découpage, mêmes plis, `Pipeline` neuf par modèle |
| Quasi-doublons | Similarité cosinus maximale test → train : 0,56 ; aucune paire au-dessus de 0,8 |
| Étiquettes mélangées | Avec des étiquettes aléatoires, la précision tombe autour du hasard (0,38 à 0,53, 2 mélanges) : aucun modèle ne dépasse nettement le hasard, donc pas de fuite d'information |
| Termes les plus influents | Mots de thème (الفلسفة, كانط, الفيلسوف / مصر, النيل, بابل), pas de bruit éditorial ni de noms de collection |

## 3. Limites

* **Jeu de test de 10 livres** : une erreur vaut 10 points. Un score de 10/10 a un intervalle de confiance à 95 % de [0,72 ; 1,00]
  et 8/10 de [0,49 ; 0,94]. Les différences entre modèles sur ce découpage ne sont pas significatives.
  La validation croisée (5 plis × 5 répétitions, groupée par livre) est donc le résultat de référence.
* **Auteurs partagés** : 5 livres de test sur 10 ont un auteur présent dans le train (par exemple 5 livres de
  محمد فؤاد شكري). Un test avec le SVM en groupant par auteur donne 0,96, comme en groupant par livre :
  l'effet semble faible, mais il n'est pas exclu.
* **Étiquettes ambiguës** : `التراث والثورة` (غالي شكري) et `العلم والحضارة` (عبد العظيم أنيس), classés « histoire » par
  Safahat, sont mal classés par les 5 modèles à toutes les répétitions
  (`results/tables/student_2_tfidf_hard_documents.csv`).
* **Beaucoup de termes pour peu de documents** : environ 2 000 termes par livre d'entraînement ; les modèles
  linéaires s'en accommodent, mais la généralisation à d'autres thèmes n'est pas garantie.
* **Couverture du vocabulaire** : 78 % des occurrences du test sont dans le vocabulaire appris sur le train
  (problème des mots hors vocabulaire que la représentation n°4 du projet doit traiter).
* **Tâche à deux classes proches du séparable** : de bons scores ici ne disent rien d'une classification
  avec plus de thèmes ou des thèmes plus voisins.

## 4. Reproduire

```bash
python -m src.preprocessing.preprocess_arabic
python -m src.vectorization.vectorize_tfidf --check-explicit
python -m src.evaluation.evaluate_tfidf
```

Les résultats de ce dépôt ont été produits avec Python 3.13 et scikit-learn 1.9.1. Les scores sont
déterministes (graine 42) ; les temps d'exécution dépendent de la machine.
