# Medical Triage POC — CHSA

## Présentation du projet

Ce projet porte sur le développement d'un prototype d'intelligence artificielle générative destiné à l'aide au triage médical initial.

L'objectif est d'étudier la capacité d'un modèle de langage à analyser des situations cliniques, à identifier leur niveau de priorité et à produire des réponses adaptées au contexte médical.

## Objectifs

- Constituer un corpus médical bilingue français-anglais.
- Assurer la qualité et la traçabilité des données.
- Adapter un modèle de langage par SFT et LoRA.
- Aligner le modèle par apprentissage de préférences avec DPO.
- Évaluer les performances, la robustesse et la sécurité des réponses.
- Mettre en place une architecture de déploiement reproductible.

## Environnement technique

- Python 3.11
- uv
- Jupyter Notebook
- Git et GitHub
- Hugging Face Datasets
- Pandas
- Pydantic
- Presidio et spaCy
- Mistral API
- Kaggle

## Étape 1 — Préparation et structuration des données

### Sources

- MediQAl
- FrenchMedMCQA
- MedQuAD
- UltraMedical-Preference

### Méthodologie

- Inventaire des sources et de leurs licences.
- Exploration et sélection des données médicales.
- Nettoyage, harmonisation et déduplication.
- Définition des schémas de données et de métadonnées.
- Désidentification automatique bilingue.
- Contrôles qualitatifs et traitements complémentaires.
- Annotation du corpus SFT assistée par Mistral.
- Conservation des préférences originales pour le DPO.
- Découpage stratifié des corpus.
- Constitution d'un jeu d'évaluation synthétique bilingue.
- Export JSONL et création d'un manifeste de versionnement.

### Résultats

| Corpus | Train | Validation | Test | Évaluation | Total |
|---|---:|---:|---:|---:|---:|
| SFT | 3 790 | 474 | 474 | 0 | 4 738 |
| DPO | 1 413 | 164 | 175 | 0 | 1 752 |
| Évaluation | 0 | 0 | 0 | 24 | 24 |
| **Total** | **5 203** | **638** | **649** | **24** | **6 514** |

### Corpus SFT

Le corpus SFT comprend des situations médicales en français et en anglais, adaptées au triage médical.

Les réponses sont structurées au format JSON et reposent sur trois niveaux d'urgence :

- Maximale.
- Modérée.
- Différée.

Les métadonnées des annotations sont conservées séparément pour assurer leur traçabilité.

### Corpus DPO

Le corpus DPO est constitué de préférences médicales anglophones issues d'UltraMedical-Preference.

Chaque exemple contient un prompt, une réponse préférée (`chosen`) et une réponse non préférée (`rejected`).

Les préférences originales sont conservées après nettoyage et désidentification afin de limiter les risques d'altération liés à une réannotation automatique.

### Jeu d'évaluation

Le jeu d'évaluation comprend 24 situations cliniques fictives, réparties équitablement entre les deux langues et les trois niveaux d'urgence.

Il est réservé à l'évaluation comparative du modèle de base, du modèle après SFT et du modèle après SFT et DPO.

### Versionnement

Version initiale des corpus : `1.0.0`.
Version actuelle : `1.0.1`.

Les fichiers médicaux sont conservés localement. Le manifeste enregistre leurs volumes, leurs tailles et leurs empreintes SHA-256.

## Documentation

- [Notebook de préparation](notebooks/01_data_preparation.ipynb)
- [Sources et licences](docs/dataset_sources.md)
- [Protection des données et démarche RGPD](docs/rgpd_documentation.md)
- [Manifeste des datasets](reports/data/dataset_manifest.json)
- [Bilan des datasets](reports/data/final_dataset_summary.csv)

## Limites

- Désidentification automatique non exhaustive.
- Absence de validation clinique indépendante démontrée.
- Annotations SFT assistées par un modèle de langage.
- Corpus DPO exclusivement anglophone.
- Différence de format entre les réponses SFT et DPO.
- Couverture partielle des situations cliniques.
- Jeu d'évaluation synthétique de taille limitée.

## Installation de l'environnement

```bash
uv sync
```

## Feuille de route

- [x] Étape 0 — Initialisation du projet.
- [x] Étape 1 — Collecte et structuration des données.
- [ ] Étape 2 — Fine-tuning supervisé et alignement par préférences.
- [ ] Étape 3 — Déploiement et validation du PoC.
- [ ] Finalisation des livrables et préparation de la soutenance.

## Avertissement

Ce projet constitue une preuve de concept expérimentale à vocation pédagogique.

Il ne constitue pas un dispositif médical validé et ne doit pas être utilisé pour prendre des décisions cliniques réelles.