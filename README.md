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
- FastAPI
- Uvicorn
- vLLM
- HTTPX
- pytest
- Docker
- RunPod
- GitHub Actions (CI/CD)
- SSH / SCP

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

Le modèle M2 a été préparé pour son utilisation avec vLLM
et déployé sur une infrastructure GPU RunPod.

Son fonctionnement a été vérifié à travers l'API de triage
médical et des requêtes d'inférence réelles sur des cas fictifs.

Les poids des modèles et les prédictions individuelles
ne sont pas publiés dans le dépôt Git.

### Versionnement

- `training-v1.0.0` : entraînements SFT et DPO.
- `training-v1.1.0` : évaluations finales et sélection
  expérimentale du modèle.

## Étape 3 — Déploiement et validation du POC

### Architecture de déploiement

Le modèle M2 est déployé sur une infrastructure GPU cloud
RunPod équipée d'une NVIDIA GeForce RTX 4090 (24 Go de VRAM).

L'architecture repose sur une séparation entre l'API métier
et le moteur d'inférence.

```mermaid
flowchart TD
    A["Utilisateur / Application cliente"]
    B["FastAPI — API de triage médical"]
    C["vLLM — Serveur d'inférence"]
    D["Modèle M2 — Qwen3-1.7B adapté par SFT et DPO"]

    A --> B
    B --> C
    C --> D
```

### API de triage médical

L'API REST développée avec FastAPI permet :

- La réception de situations cliniques en français et en anglais.
- La validation des données entrantes.
- La transmission des requêtes au serveur vLLM.
- La validation structurelle des réponses générées.
- La gestion des erreurs.
- L'authentification par clé API.
- La journalisation des interactions.
- La prise en compte de réponses à des questions complémentaires.

Une interface Swagger permet de consulter la documentation
interactive et de tester les endpoints.

### Conteneurisation

Un Dockerfile permet de construire une image reproductible
de l'API métier. Sa construction est vérifiée par le
pipeline d'intégration continue.

Dans l'environnement RunPod utilisé pour le POC,
FastAPI et vLLM sont exécutés dans des environnements
Python distincts, à l'aide de scripts de démarrage dédiés.

Le déploiement automatisé repose sur un transfert
du code source et une exécution distante via SSH.

### Intégration et déploiement continus (CI/CD)

Deux workflows GitHub Actions ont été mis en place :

- `ci.yml` : exécution des tests automatisés et vérification
  de la construction de l'image Docker.
- `cd.yml` : déploiement automatisé de l'application sur RunPod
  après validation du pipeline CI sur la branche principale.

Le pipeline de déploiement comprend :

1. La récupération du code source.
2. L'installation des dépendances de l'API.
3. L'exécution des tests avant déploiement.
4. La configuration et la vérification de la connexion SSH.
5. La préparation de l'archive de déploiement.
6. Le transfert des fichiers vers RunPod.
7. L'exécution du script de déploiement.
8. La confirmation du déploiement.

Les informations sensibles nécessaires au déploiement sont
conservées dans les secrets GitHub Actions.

Le pipeline CI/CD a été exécuté avec succès et le fonctionnement
de l'API déployée a été vérifié depuis Swagger.

### Journalisation et traçabilité

Les interactions avec l'API sont journalisées au format JSONL.

Les informations enregistrées comprennent notamment :

- L'horodatage.
- L'identifiant unique de la requête.
- Le nom du modèle servi.
- La langue de la requête.
- Le statut du traitement.
- La latence.
- Le niveau d'urgence prédit.
- La conformité structurelle de la réponse.
- Le type d'erreur éventuel.

Le journal applicatif ne conserve pas le texte intégral des
situations cliniques ni celui des réponses générées.

### Évaluation des performances du déploiement

Les performances du modèle M2 déployé avec vLLM ont été
évaluées sur une infrastructure NVIDIA RTX 4090 (24 Go).

#### Benchmark fonctionnel

Le benchmark repose sur 24 situations cliniques fictives
et bilingues.

| Indicateur | Résultat |
|---|---:|
| Nombre de requêtes | 24 |
| Taux de réussite technique | 100 % |
| Accuracy | 91,67 % |
| Recall urgence maximale | 100 % |
| Latence moyenne | 1,008 s |
| Latence médiane | 0,906 s |
| Latence P95 | 1,412 s |
| Latence maximale | 1,495 s |
| Débit | 0,98 requête/s |

#### Tests de charge

Trois niveaux de concurrence ont été évalués, avec
24 requêtes par configuration.

| Indicateur | Concurrence 1 | Concurrence 4 | Concurrence 8 |
|---|---:|---:|---:|
| Taux de réussite | 100 % | 100 % | 100 % |
| Accuracy | 91,67 % | 87,50 % | 91,67 % |
| Recall urgence maximale | 100 % | 100 % | 100 % |
| Latence moyenne | 0,995 s | 1,169 s | 1,368 s |
| Latence P95 | 1,400 s | 1,613 s | 2,103 s |
| Débit (requêtes/s) | 1,00 | 3,22 | 5,48 |
| Durée totale | 23,88 s | 7,45 s | 4,38 s |

Le passage d'une concurrence de 1 à 8 permet de
multiplier le débit par environ 5,45, avec une
augmentation de la latence moyenne de 37,4 %.

Aucune erreur technique n'a été observée sur les
72 requêtes exécutées lors des tests de charge.

Une variation des performances de classification est
observée selon les configurations, sans qu'un lien
causal avec la concurrence puisse être établi.

Ces résultats illustrent la faisabilité technique du
déploiement et sa capacité à traiter plusieurs requêtes
simultanément dans les conditions expérimentales étudiées.

Ils ne constituent toutefois ni une validation clinique
ni une validation de la capacité du système à supporter
une charge hospitalière réelle.

#### Coût de l'infrastructure

Le tarif de l'instance GPU RunPod utilisée est
d'environ 0,90 USD par heure de fonctionnement.

L'arrêt du Pod permet de suspendre la facturation GPU,
tout en conservant une facturation liée au stockage
persistant.

#### Reproductibilité

Les scripts de benchmark sont disponibles dans
`scripts/deployment/`.

Les résultats sont conservés dans `reports/deployment/` :

- [Benchmark fonctionnel](reports/deployment/benchmark_summary.json)
- [Tests de charge](reports/deployment/load_test_summary.csv)

### Démonstration

Une démonstration vidéo du POC déployé a été enregistrée
afin de présenter son fonctionnement, son interface Swagger,
son infrastructure cloud et sa traçabilité.

### Limites du déploiement

- Dépendance à la disponibilité des ressources GPU cloud.
- Coûts d'infrastructure liés au temps d'utilisation.
- Déploiement expérimental sur une seule instance GPU.
- Absence d'intégration réelle à un système hospitalier.
- Absence de validation pour une utilisation clinique réelle.

### Versionnement du déploiement

- `deployment-v1.0.0` : première version fonctionnelle
  du déploiement sur RunPod.
- `deployment-v1.1.0` : déploiement automatisé avec
  validation du pipeline CI/CD.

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
- [Scripts de déploiement](scripts/deployment/)
- [Rapports de performance du déploiement](reports/deployment/)
- [Dockerfile](Dockerfile)
- [Tests automatisés](tests/)
- [Workflow CI](.github/workflows/ci.yml)
- [Workflow CD](.github/workflows/cd.yml)
- [Documentation technique du déploiement](docs/deployment.md)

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
- [x] Étape 3 — Déploiement et validation technique du POC.
- [ ] Finalisation des livrables et préparation de la soutenance.

## Avertissement

Ce projet constitue une preuve de concept expérimentale à vocation pédagogique.

Il ne constitue pas un dispositif médical validé et ne doit pas être utilisé pour prendre des décisions cliniques réelles.