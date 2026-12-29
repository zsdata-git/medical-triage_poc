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
- PyTorch
- Hugging Face Transformers
- Unsloth
- PEFT (LoRA / QLoRA)
- TRL (SFTTrainer et DPOTrainer)
- scikit-learn
- Matplotlib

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

## Étape 2 — Fine-tuning supervisé et alignement par préférences

### Versions du modèle

| Version | Description |
|---|---|
| M0 | Qwen3-1.7B-Base |
| M1 | Modèle spécialisé par SFT avec QLoRA |
| M2 | Modèle M1 aligné par DPO |

### Méthodologie

- Évaluation initiale du modèle de référence.
- Entraînements pilotes SFT et DPO.
- Fine-tuning supervisé avec QLoRA en quantification 4 bits.
- Alignement par préférences avec DPO.
- Sauvegarde des checkpoints et des adaptateurs.
- Suivi des expérimentations par logs et courbes d'apprentissage.
- Évaluations intermédiaires et finales.
- Contrôles d'intégrité et de chevauchement exact des données.
- Analyse qualitative des réponses et des risques de sécurité.

### Hyperparamètres

| Paramètre | SFT | DPO |
|---|---:|---:|
| Seed | 42 | 42 |
| Learning rate | 2e-4 | 5e-6 |
| Epochs | 2 | 1 |
| Batch size | 2 | 1 |
| Gradient accumulation | 8 | 16 |
| Rang LoRA | 16 | 16 |
| Alpha LoRA | 32 | 32 |
| Longueur maximale | 2048 | 2048 |
| Beta | — | 0.1 |

### Résultats sur le jeu SFT test

| Métrique | M0 | M1 | M2 |
|---|---:|---:|---:|
| Accuracy | 21,10 % | 87,13 % | 87,13 % |
| Macro F1 | 21,89 % | 67,06 % | 67,06 % |
| Recall urgence maximale | 23,94 % | 87,32 % | 87,32 % |
| Conformité structurelle | 33,12 % | 100 % | 100 % |
| Latence moyenne | 6,20 s | 3,40 s | 3,44 s |

Le SFT améliore les performances de classification et la
conformité structurelle des réponses.

Le DPO préserve ces performances et améliore l'alignement
relatif des préférences, avec une reward accuracy de 74,86 %
sur le jeu DPO test.

### Sélection du modèle final

M2 est retenu pour la poursuite expérimentale du POC,
car il intègre les deux phases d'apprentissage et conserve
les performances de classification acquises par SFT.

Ce choix ne démontre pas une supériorité clinique de M2
sur M1.

Les objectifs de macro F1 et de rappel des urgences maximales
ne sont pas atteints sur le jeu SFT test.

### Ressources et coûts

Les entraînements ont été réalisés sur l'environnement GPU
Kaggle.

| Indicateur | SFT | DPO |
|---|---:|---:|
| Durée d'entraînement | 69,89 min | 39,29 min |
| Pic mémoire GPU mesuré | 8,83 Go | 4,19 Go |

La durée cumulée des entraînements principaux est d'environ
1,82 heure.

La consommation affichée pour l'annotation Mistral est
de 40,28 €.

Les entraînements ont bénéficié du quota gratuit Kaggle.
Une estimation des coûts sur infrastructure payante est
également disponible dans les rapports d'évaluation.

### Reproductibilité

Les scripts d'entraînement sont disponibles dans le dossier
`scripts/` :

- [Entraînement SFT](scripts/train_sft.py)
- [Entraînement DPO](scripts/train_dpo.py)

Ces scripts sont dérivés du notebook d'expérimentation.
Leur syntaxe et leurs interfaces en ligne de commande ont
été vérifiées. Leur exécution autonome complète sur GPU
n'a pas été retestée.

### Sauvegarde et réutilisation des modèles

Les adaptateurs entraînés sont conservés localement :

- `models/sft/M1/`
- `models/dpo/M2/`

Chaque adaptateur comprend notamment ses poids LoRA,
sa configuration et les fichiers du tokenizer.

Le modèle de base utilisé pendant les entraînements est :

`unsloth/Qwen3-1.7B-Base-unsloth-bnb-4bit`

La réutilisation de M2 nécessite le chargement d'un modèle
de base compatible et de son adaptateur LoRA.

Aucun nouvel entraînement n'est nécessaire pour réutiliser
les poids sauvegardés.

La préparation du modèle pour vLLM et la validation de son
chargement dans l'environnement de déploiement seront
réalisées à l'étape 3.

Les poids des modèles et les prédictions individuelles
ne sont pas publiés dans le dépôt Git.

### Versionnement

- `training-v1.0.0` : entraînements SFT et DPO.
- `training-v1.1.0` : évaluations finales et sélection
  expérimentale du modèle.

## Documentation

- [Notebook de préparation](notebooks/01_data_preparation.ipynb)
- [Sources et licences](docs/dataset_sources.md)
- [Protection des données et démarche RGPD](docs/rgpd_documentation.md)
- [Manifeste des datasets](reports/data/dataset_manifest.json)
- [Bilan des datasets](reports/data/final_dataset_summary.csv)
- [Notebook d'entraînement GPU](notebooks/02_model_training_gpu.ipynb)
- [Rapports du modèle de référence](reports/baseline/)
- [Rapports SFT](reports/sft/)
- [Rapports DPO](reports/dpo/)
- [Rapports d'évaluation finale](reports/final_evaluation/)

## Limites

- Désidentification automatique non exhaustive.
- Absence de validation clinique indépendante démontrée.
- Annotations SFT assistées par un modèle de langage.
- Corpus DPO exclusivement anglophone.
- Différence de format entre les réponses SFT et DPO.
- Couverture partielle des situations cliniques.
- Jeu d'évaluation synthétique de taille limitée.
- Déséquilibre des classes d'urgence du corpus SFT.
- Objectifs de macro F1 et de rappel des urgences maximales non atteints.
- Persistance d'hallucinations et d'omissions médicales.
- Absence d'amélioration de la classification après DPO.
- Absence de recherche systématique des hyperparamètres.
- Absence de validation clinique du modèle final.

## Installation de l'environnement

```bash
uv sync
```

## Feuille de route

- [x] Étape 0 — Initialisation du projet.
- [x] Étape 1 — Collecte et structuration des données.
- [x] Étape 2 — Fine-tuning supervisé et alignement par préférences.
- [ ] Étape 3 — Déploiement et validation du PoC.
- [ ] Finalisation des livrables et préparation de la soutenance.

## Avertissement

Ce projet constitue une preuve de concept expérimentale à vocation pédagogique.

Il ne constitue pas un dispositif médical validé et ne doit pas être utilisé pour prendre des décisions cliniques réelles.