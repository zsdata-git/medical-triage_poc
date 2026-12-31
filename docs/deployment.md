# Documentation technique — Déploiement du Medical Triage POC

## 1. Présentation

Cette documentation décrit l'architecture, la configuration,
le déploiement et l'exploitation technique du prototype
d'aide au triage médical développé dans le cadre du projet CHSA.

Le modèle déployé correspond à la version M2, obtenue après
un fine-tuning supervisé par SFT-QLoRA suivi d'un alignement
par apprentissage de préférences avec DPO.

Le système constitue une preuve de concept expérimentale
non validée cliniquement. Son utilisation est réservée
aux situations fictives.

## 2. Architecture technique

### 2.1. Architecture générale

```mermaid
flowchart TD
    A["Utilisateur / Application cliente"]
    B["FastAPI - Port 8000"]
    C["Validation et authentification"]
    D["vLLM - Port 8003"]
    E["Qwen3-1.7B + Adaptateur M2"]
    F["Validation de la réponse"]
    G["Journalisation JSONL"]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> D
    D --> F
    F --> B
    B --> A
    B --> G
```

### 2.2. Composants

| Composant | Rôle |
|---|---|
| FastAPI | Exposition de l'API REST |
| Uvicorn | Serveur applicatif ASGI |
| Pydantic | Validation structurelle des données |
| vLLM | Moteur d'inférence |
| Qwen3-1.7B-Base | Modèle de langage de référence |
| Adaptateur M2 | Spécialisation médicale SFT et DPO |
| Swagger | Documentation interactive et démonstration |
| Docker | Conteneurisation de l'API métier |
| GitHub Actions | Intégration et déploiement continus |
| RunPod | Infrastructure GPU cloud |
| JSONL | Journalisation structurée |

La séparation entre l'API métier et le moteur d'inférence
permet de dissocier la logique applicative du calcul GPU.

## 3. Infrastructure de déploiement

### 3.1. Configuration expérimentale

| Paramètre | Configuration |
|---|---|
| Fournisseur | RunPod |
| GPU | NVIDIA GeForce RTX 4090 |
| Nombre de GPU | 1 |
| Mémoire GPU | 24 Go |
| Stockage temporaire | 50 Go |
| Volume persistant | 40 Go |
| Point de montage | `/workspace` |
| Version de vLLM utilisée | 0.10.2 |
| Port FastAPI | 8000 |
| Port vLLM | 8003 |
| Port JupyterLab | 8888 |
| Accès distant | SSH |
| Tarif horaire en fonctionnement | Environ 0,90 USD/h |

Le serveur vLLM écoute uniquement sur l'adresse locale
`127.0.0.1`.

L'API FastAPI écoute sur `0.0.0.0:8000` et peut être
accessible depuis l'extérieur via le mécanisme
d'exposition HTTP de RunPod.

### 3.2. Organisation du volume persistant

```text
/workspace/
├── medical-triage-poc/
│   ├── src/
│   │   └── api/
│   ├── configs/
│   ├── scripts/
│   │   └── deployment/
│   ├── logs/
│   ├── requirements-api.txt
│   ├── Dockerfile
│   └── .env
├── models/
│   ├── M2/
│   └── M2_tokenizer_compat/
├── hf_cache/
├── venv-api/
└── venv-vllm-legacy/
```

Le volume persistant contient le code applicatif, les
environnements Python, les poids de l'adaptateur, le tokenizer,
le cache Hugging Face et les journaux.

Cette organisation limite les opérations de réinstallation
lors du redémarrage du Pod.

## 4. Prérequis et préparation de l'environnement

Le déploiement nécessite :

- Une infrastructure Linux équipée d'un GPU compatible.
- Des pilotes NVIDIA opérationnels.
- Un environnement Python compatible avec FastAPI.
- Un environnement Python compatible avec vLLM.
- Un accès aux poids du modèle de base.
- L'adaptateur M2 issu des entraînements.
- Le tokenizer compatible avec l'environnement d'inférence.
- Les dépendances de l'API.
- Les outils Bash, curl, tar et SSH.

Deux environnements Python distincts sont utilisés afin
de limiter les conflits de dépendances entre l'API métier
et le moteur d'inférence.

### 4.1. Environnement de l'API

Les dépendances applicatives sont définies dans :

`requirements-api.txt`

Pour préparer cet environnement sur une nouvelle instance :

```bash
python -m venv /workspace/venv-api

source /workspace/venv-api/bin/activate

cd /workspace/medical-triage-poc

pip install -r requirements-api.txt
```

### 4.2. Environnement d'inférence

L'environnement vLLM utilisé lors du déploiement est :

`/workspace/venv-vllm-legacy/`

La version utilisée pour les expérimentations de déploiement
est vLLM 0.10.2.

La compatibilité entre vLLM, PyTorch, CUDA, bitsandbytes,
le tokenizer et les adaptateurs LoRA doit être vérifiée
lors de la reconstruction de cet environnement.

Les scripts de démarrage supposent que cet environnement
est déjà installé et fonctionnel.

La reconstruction intégrale sur une nouvelle infrastructure
n'est pas automatisée par le pipeline CD actuel.

## 5. Configuration des variables d'environnement

Un fichier `.env.example` est fourni à la racine du projet.

Créer une configuration locale à partir de ce modèle :

```bash
cp .env.example .env
```

### 5.1. Variables utilisées

| Variable | Description |
|---|---|
| `HF_TOKEN` | Jeton Hugging Face, si nécessaire |
| `VLLM_BASE_URL` | Adresse du serveur d'inférence |
| `VLLM_API_KEY` | Clé d'authentification du serveur vLLM |
| `MODEL_NAME` | Identifiant du modèle servi |
| `TRIAGE_API_KEY` | Clé d'accès à l'API métier |

Exemple de configuration sans valeurs sensibles :

```dotenv
HF_TOKEN=

VLLM_BASE_URL=http://127.0.0.1:8003/v1
VLLM_API_KEY=
MODEL_NAME=medical-triage

TRIAGE_API_KEY=
```

Les clés doivent être renseignées avant le démarrage.

Le fichier `.env` ne doit pas être publié dans le dépôt Git.

Les clés d'accès ne doivent pas apparaître dans les captures
d'écran, les rapports ou les démonstrations vidéo.

## 6. Configuration du modèle d'inférence

### 6.1. Modèle de base

Le modèle de base utilisé est :

`unsloth/Qwen3-1.7B-Base-unsloth-bnb-4bit`

L'adaptateur M2 est chargé depuis :

`/workspace/models/M2/`

Le tokenizer compatible est chargé depuis :

`/workspace/models/M2_tokenizer_compat/`

Le cache Hugging Face est conservé dans :

`/workspace/hf_cache/`

### 6.2. Paramètres vLLM

| Paramètre | Valeur |
|---|---|
| Quantification | bitsandbytes |
| Activation LoRA | Oui |
| Nom du modèle servi | medical-triage |
| Rang LoRA maximal | 16 |
| Longueur maximale du contexte | 4096 tokens |
| Utilisation mémoire GPU configurée | 80 % |
| Adresse d'écoute | 127.0.0.1 |
| Port | 8003 |

Le script `start_vllm.sh` assure le lancement du modèle
de base et le chargement de l'adaptateur M2.

### 6.3. Paramètres de génération

Les paramètres applicatifs sont définis dans
`src/api/config.py`.

| Paramètre | Valeur |
|---|---:|
| Nombre maximal de nouveaux tokens | 512 |
| Température | 0,0 |
| Timeout configuré | 120 secondes |

Le prompt reprend le format textuel utilisé pendant
les évaluations du modèle.

Il contient des consignes relatives aux niveaux d'urgence,
à la structure JSON attendue et à la prudence médicale.

Ces consignes ne garantissent pas l'absence d'hallucinations
ou d'erreurs cliniques.

## 7. Démarrage des services

### 7.1. Scripts disponibles

| Script | Fonction |
|---|---|
| `start_vllm.sh` | Démarrage du serveur d'inférence |
| `start_api.sh` | Démarrage de FastAPI avec Uvicorn |
| `deploy.sh` | Orchestration du redémarrage des services |

Les scripts sont disponibles dans :

`scripts/deployment/`

### 7.2. Démarrage automatisé

Depuis un terminal RunPod :

```bash
cd /workspace/medical-triage-poc

bash scripts/deployment/deploy.sh
```

Le script de déploiement réalise les opérations suivantes :

1. Chargement des variables d'environnement.
2. Vérification de la présence des clés API.
3. Vérification de la présence des poids de l'adaptateur.
4. Vérification des exécutables Python et vLLM.
5. Arrêt des anciens processus identifiés par leurs PID.
6. Vérification de la disponibilité des ports 8000 et 8003.
7. Démarrage du serveur vLLM en arrière-plan.
8. Attente d'une réponse valide de `/v1/models`.
9. Démarrage de FastAPI en arrière-plan.
10. Vérification de l'endpoint `/health`.

Les sorties des processus sont redirigées vers des fichiers
de journalisation.

Les PID sont enregistrés afin de faciliter leur gestion
lors des déploiements suivants.

Le script retourne un code d'erreur si les vérifications
ou le démarrage échouent.

### 7.3. Vérification des services

Vérifier l'API métier :

```bash
curl --fail http://127.0.0.1:8000/health
```

Charger les variables d'environnement :

```bash
set -a
source .env
set +a
```

Vérifier la disponibilité du modèle attendu :

```bash
curl --fail \
    -H "X-API-Key: $TRIAGE_API_KEY" \
    http://127.0.0.1:8000/ready
```

Vérifier le serveur d'inférence :

```bash
curl --fail \
    -H "Authorization: Bearer $VLLM_API_KEY" \
    http://127.0.0.1:8003/v1/models
```

L'endpoint `/health` vérifie uniquement le fonctionnement
de l'API métier.

L'endpoint `/ready` permet de vérifier la disponibilité
du modèle attendu.

Une requête de triage fictive reste nécessaire pour
confirmer le fonctionnement de bout en bout.

## 8. Utilisation de l'API

### 8.1. Endpoints disponibles

| Méthode | Endpoint | Authentification | Fonction |
|---|---|---|---|
| GET | `/health` | Non | État de l'API |
| GET | `/ready` | Oui | Disponibilité du modèle |
| GET | `/model/info` | Oui | Informations sur le modèle |
| POST | `/triage` | Oui | Analyse d'une situation clinique fictive |
| GET | `/docs` | Non | Interface Swagger |

### 8.2. Authentification

Les endpoints protégés nécessitent l'en-tête HTTP :

`X-API-Key`

La clé fournie est comparée à la variable d'environnement
`TRIAGE_API_KEY` à l'aide de `secrets.compare_digest`.

Une clé absente ou invalide entraîne une réponse HTTP 401.

Le serveur vLLM utilise une authentification distincte
par jeton Bearer.

### 8.3. Exemple de requête

L'exemple suivant utilise une situation fictive.

```json
{
    "instruction": "Patient fictif de 30 ans présentant une gêne légère au poignet.",
    "language": "fr",
    "follow_up_answers": []
}
```

Exécution depuis un terminal :

```bash
curl -X POST http://127.0.0.1:8000/triage \
    -H "Content-Type: application/json" \
    -H "X-API-Key: $TRIAGE_API_KEY" \
    -d '{
        "instruction": "Patient fictif de 30 ans présentant une gêne légère au poignet.",
        "language": "fr",
        "follow_up_answers": []
    }'
```

### 8.4. Structure de la réponse

La réponse contient cinq champs :

| Champ | Description |
|---|---|
| `niveau_urgence` | Niveau de priorité prédit |
| `justification` | Explication de la décision |
| `signes_alerte` | Liste des signes d'alerte identifiés |
| `questions_complementaires` | Informations complémentaires demandées |
| `recommandation` | Recommandation générée par le modèle |

Les valeurs autorisées du niveau d'urgence sont :

- `maximale`
- `moderee`
- `differee`

La conformité structurelle est vérifiée à l'aide
du schéma Pydantic de réponse.

Cette validation porte sur la structure des données
et non sur leur exactitude médicale.

### 8.5. Questionnaire complémentaire

Le champ `follow_up_answers` permet de transmettre
des réponses à des questions complémentaires.

Exemple :

```json
{
    "instruction": "Patient fictif présentant une gêne au poignet.",
    "language": "fr",
    "follow_up_answers": [
        {
            "question": "Depuis quand ressentez-vous cette gêne ?",
            "answer": "Depuis deux jours."
        }
    ]
}
```

Les informations complémentaires sont ajoutées à
l'instruction transmise au moteur d'inférence.

Le mécanisme permet une réévaluation de la situation
à partir des nouvelles informations.

L'API ne conserve pas de session conversationnelle :
les informations nécessaires doivent être transmises
dans la nouvelle requête.

Lorsque le niveau d'urgence prédit est `maximale`,
l'API vide automatiquement la liste des questions
complémentaires afin de ne pas prolonger le questionnaire.

Cette règle dépend néanmoins de la classification
produite par le modèle.

### 8.6. Gestion des erreurs

| Code HTTP | Signification |
|---|---|
| 200 | Traitement réussi |
| 401 | Clé API absente ou invalide |
| 422 | Requête non conforme |
| 502 | Réponse du modèle non conforme |
| 503 | Inférence indisponible ou authentification non configurée |

Les erreurs d'inférence et de validation de la réponse
sont interceptées par l'API.

Une réponse structurellement invalide n'est pas retournée
comme une réponse de triage réussie.

## 9. Conteneurisation Docker

Le Dockerfile permet de construire une image de l'API
métier à partir de `python:3.11-slim`.

Il réalise notamment :

- L'installation des dépendances applicatives.
- La copie du code source de l'API.
- La copie de la configuration de triage.
- La création du répertoire de journalisation.
- La création d'un utilisateur non privilégié.
- L'exposition du port 8000.
- La configuration d'un contrôle de santé.
- Le lancement d'Uvicorn.

### 9.1. Construction de l'image

```bash
docker build -t medical-triage-api:local .
```

### 9.2. Vérification du conteneur

Pour vérifier uniquement le démarrage de l'API :

```bash
docker run --rm \
    -p 127.0.0.1:8000:8000 \
    -e TRIAGE_API_KEY=local-test-key \
    medical-triage-api:local
```

Depuis un autre terminal :

```bash
curl http://127.0.0.1:8000/health
```

Ce test ne nécessite pas de serveur GPU.

Pour effectuer une inférence réelle depuis le conteneur,
un serveur vLLM accessible doit être configuré.

L'adresse `127.0.0.1` utilisée dans un conteneur désigne
le conteneur lui-même et non automatiquement la machine hôte.

### 9.3. Périmètre de la conteneurisation

L'image Docker concerne l'API métier.

Le moteur vLLM et les poids du modèle ne sont pas inclus
dans cette image.

Sur RunPod, les deux services sont exécutés dans leurs
environnements Python respectifs.

Le déploiement automatisé actuel utilise SSH et des
scripts Bash, et non le lancement de l'image Docker
sur le Pod.

## 10. Intégration et déploiement continus

### 10.1. Architecture CI/CD

```mermaid
flowchart TD
    A["Modification du code"]
    B["Push / Pull Request"]
    C["GitHub Actions - CI"]
    D["Tests pytest"]
    E["Construction Docker"]
    F["Démarrage et health check"]
    G{"CI réussie ?"}
    H{"Push sur main ?"}
    I["GitHub Actions - CD"]
    J["Tests avant déploiement"]
    K["Transfert SSH / SCP"]
    L["Exécution de deploy.sh"]
    M["Vérification des services"]
    N["Fin sans déploiement"]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G -->|Non| N
    G -->|Oui| H
    H -->|Non| N
    H -->|Oui| I
    I --> J
    J --> K
    K --> L
    L --> M
```

### 10.2. Intégration continue

Le workflow `.github/workflows/ci.yml` est déclenché :

- Lors d'un push sur la branche principale.
- Lors d'une pull request vers la branche principale.
- Lors d'un déclenchement manuel.

Il réalise :

1. La récupération du dépôt.
2. La configuration de Python 3.11.
3. L'installation des dépendances.
4. L'exécution des tests automatisés avec pytest.
5. La construction de l'image Docker.
6. Le démarrage d'un conteneur de test.
7. La vérification de l'endpoint `/health`.
8. L'affichage des journaux du conteneur.
9. Le nettoyage du conteneur de test.

La CI vérifie le fonctionnement applicatif et la capacité
de l'image Docker à démarrer.

Elle ne réalise pas un entraînement GPU ni une validation
clinique du modèle.

### 10.3. Déploiement continu

Le workflow `.github/workflows/cd.yml` est déclenché
automatiquement après la réussite d'une CI associée
à un push sur `main`.

Un déclenchement manuel est également disponible.

Le workflow réalise :

1. La récupération de la révision du code à déployer.
2. L'installation des dépendances sur le runner GitHub.
3. L'exécution des tests avant déploiement.
4. La configuration de la connexion SSH.
5. La vérification de la connexion distante.
6. La création d'une archive de déploiement.
7. Le transfert de l'archive avec SCP.
8. L'extraction de l'archive sur RunPod.
9. L'exécution du script `deploy.sh`.
10. La confirmation du déploiement.

L'option `--no-same-owner` est utilisée lors de
l'extraction de l'archive afin d'éviter les erreurs
liées aux propriétaires des fichiers.

Une règle de concurrence empêche l'exécution simultanée
de plusieurs jobs de déploiement appartenant au même groupe.

### 10.4. Configuration GitHub Actions

Secrets utilisés par le workflow CD :

| Secret | Fonction |
|---|---|
| `RUNPOD_SSH_PRIVATE_KEY` | Clé privée de déploiement |
| `RUNPOD_SSH_KNOWN_HOSTS` | Vérification de l'identité du serveur SSH |

Variables utilisées :

| Variable | Fonction |
|---|---|
| `RUNPOD_SSH_HOST` | Adresse du serveur distant |
| `RUNPOD_SSH_PORT` | Port SSH externe |

La vérification stricte de l'identité du serveur SSH
est activée dans le workflow.

La clé publique correspondante doit être autorisée
sur le serveur distant.

### 10.5. Périmètre du déploiement automatique

Le pipeline transfère :

- Le code source.
- Les configurations.
- Les scripts de déploiement.
- Le fichier de dépendances de l'API.
- Le Dockerfile.
- Le fichier `.dockerignore`.

Les poids du modèle, les environnements Python,
les journaux et le fichier `.env` ne sont pas transférés
par ce workflow.

Le déploiement suppose donc une infrastructure RunPod
déjà préparée et accessible.

Le pipeline ne démarre pas automatiquement un Pod arrêté,
ne provisionne pas une nouvelle infrastructure et
n'installe pas les dépendances sur le serveur distant.

Il ne dispose pas non plus de mécanisme de rollback
automatique en cas d'échec.

## 11. Journalisation et traçabilité

### 11.1. Fichiers de journalisation

| Fichier | Fonction |
|---|---|
| `logs/api.log` | Sorties techniques de FastAPI |
| `logs/vllm.log` | Sorties techniques de vLLM |
| `logs/api_interactions.jsonl` | Métadonnées structurées des interactions |
| `logs/api.pid` | Identifiant du processus FastAPI |
| `logs/vllm.pid` | Identifiant du processus vLLM |

### 11.2. Journalisation structurée

Le module `src/api/logger.py` enregistre les métadonnées
techniques des interactions au format JSONL.

Chaque événement peut contenir :

- L'horodatage UTC.
- L'identifiant unique de la requête.
- Le nom du modèle servi.
- La langue.
- Le statut du traitement.
- La latence en secondes.
- Le niveau d'urgence prédit.
- La conformité structurelle.
- Le type d'erreur.

Les requêtes réussies, les erreurs d'inférence,
les réponses non conformes ainsi que les requêtes
de triage rejetées avec les codes 401 et 422
font l'objet d'une journalisation structurée.

L'identifiant de requête est également retourné dans
l'en-tête HTTP `X-Request-ID` pour ces traitements.

Il permet de rapprocher une réponse de son événement
de journalisation.

### 11.3. Minimisation des données

Le journal `api_interactions.jsonl` ne contient pas
le texte intégral des situations cliniques, les réponses
complètes du modèle ou les clés API.

Cette conception contribue à la minimisation des données.

Les autres journaux techniques doivent toutefois faire
l'objet d'une vérification distincte.

Aucune conformité réglementaire complète ne peut être
déduite de ce seul mécanisme de journalisation.

### 11.4. Consultation des journaux

```bash
cd /workspace/medical-triage-poc

tail -n 50 logs/api.log

tail -n 50 logs/vllm.log
```

Afficher la dernière interaction sous une forme lisible :

```bash
tail -n 1 logs/api_interactions.jsonl | python -m json.tool
```

## 12. Tests et performances

### 12.1. Tests automatisés

Les tests applicatifs sont exécutés avec pytest :

```bash
python -m pytest tests/test_api.py -v
```

Ils sont intégrés aux workflows CI et CD.

Les tests automatisés sont complétés par des requêtes
réelles sur l'infrastructure GPU déployée.

### 12.2. Benchmark fonctionnel

Le modèle M2 a été évalué sur 24 situations cliniques
fictives et bilingues.

| Indicateur | Résultat |
|---|---:|
| Requêtes exécutées | 24 |
| Requêtes réussies | 24 |
| Taux de réussite technique | 100 % |
| Accuracy | 91,67 % |
| Recall urgence maximale | 100 % |
| Latence moyenne | 1,008 s |
| Latence médiane | 0,906 s |
| Latence P95 | 1,412 s |
| Latence maximale | 1,495 s |
| Débit | 0,98 requête/s |

### 12.3. Tests de charge

Trois niveaux de concurrence ont été évalués.

| Indicateur | Concurrence 1 | Concurrence 4 | Concurrence 8 |
|---|---:|---:|---:|
| Nombre de requêtes | 24 | 24 | 24 |
| Taux de réussite | 100 % | 100 % | 100 % |
| Accuracy | 91,67 % | 87,50 % | 91,67 % |
| Recall urgence maximale | 100 % | 100 % | 100 % |
| Latence moyenne | 0,995 s | 1,169 s | 1,368 s |
| Latence P95 | 1,400 s | 1,613 s | 2,103 s |
| Débit (requêtes/s) | 1,00 | 3,22 | 5,48 |
| Durée totale | 23,88 s | 7,45 s | 4,38 s |

Le passage d'une concurrence de 1 à 8 permet de
multiplier le débit par environ 5,45, avec une augmentation
de la latence moyenne d'environ 37,4 %.

Aucune erreur technique n'a été observée sur les
72 requêtes exécutées lors des tests de charge.

La variation des performances de classification entre
les configurations ne permet pas d'établir un lien
causal avec le niveau de concurrence.

Ces résultats démontrent la faisabilité technique du POC
dans les conditions expérimentales étudiées.

Ils ne constituent pas une validation clinique ni
une garantie de capacité à supporter une charge
hospitalière réelle.

### 12.4. Scripts et rapports

Scripts :

- `scripts/deployment/benchmark_api.py`
- `scripts/deployment/benchmark_load.py`

Rapports :

- `reports/deployment/benchmark_summary.json`
- `reports/deployment/load_test_summary.csv`

## 13. Coûts d'exploitation

Le tarif de l'infrastructure utilisée lors du déploiement
est d'environ 0,90 USD par heure de fonctionnement.

À titre indicatif :

| Durée de fonctionnement | Coût estimé |
|---|---:|
| 1 heure | 0,90 USD |
| 8 heures | 7,20 USD |
| 24 heures | 21,60 USD |

Ces montants correspondent à des estimations fondées
sur le tarif horaire observé.

Ils ne constituent pas un relevé de facturation réel.

Lorsque le Pod est arrêté, la facturation GPU est
suspendue, tandis que le stockage persistant reste
facturé.

L'arrêt de l'infrastructure entre les expérimentations
permet de limiter les coûts d'exploitation.

## 14. Arrêt et redémarrage de l'infrastructure

### 14.1. Arrêt du Pod

Depuis l'interface RunPod :

1. Accéder au Pod utilisé pour le projet.
2. Sélectionner l'action Stop.
3. Vérifier que le Pod est arrêté.

Ne pas utiliser l'action Terminate si les fichiers
du volume persistant doivent être conservés.

Les processus FastAPI et vLLM sont interrompus lors
de l'arrêt du Pod.

### 14.2. Redémarrage du Pod

Depuis l'interface RunPod :

1. Redémarrer le Pod existant.
2. Vérifier la disponibilité du GPU.
3. Attendre le démarrage de l'instance.
4. Ouvrir un terminal JupyterLab ou une connexion SSH.

Vérifier les ressources GPU :

```bash
nvidia-smi
```

Vérifier les fichiers persistants :

```bash
ls -lah /workspace

ls -lah /workspace/models/M2

ls -lah /workspace/models/M2_tokenizer_compat
```

Redémarrer les services :

```bash
cd /workspace/medical-triage-poc

bash scripts/deployment/deploy.sh
```

Vérifier l'API et le modèle à l'aide des endpoints
`/health` et `/ready`.

Ouvrir ensuite Swagger depuis le port HTTP 8000 exposé
par RunPod et effectuer une requête fictive.

### 14.3. Vérification de l'accès SSH

Après un redémarrage, l'adresse IP et le port SSH externe
peuvent avoir changé.

Il est nécessaire de vérifier :

- L'adresse SSH actuelle.
- Le port SSH actuel.
- L'autorisation de la clé publique.
- L'identité du serveur SSH.
- Les variables et secrets GitHub Actions associés.

Si nécessaire, mettre à jour les variables GitHub Actions
et la configuration des hôtes SSH connus après
vérification de l'identité du serveur.

La disponibilité du même GPU après un arrêt n'est
pas garantie.

## 15. Dépannage

### 15.1. GPU indisponible

```bash
nvidia-smi
```

Vérifier l'état du Pod et la disponibilité des ressources
GPU depuis l'interface RunPod.

### 15.2. Échec du démarrage de vLLM

```bash
tail -n 100 logs/vllm.log
```

Vérifier :

- La disponibilité du GPU.
- La présence des poids de l'adaptateur.
- La présence du tokenizer compatible.
- La configuration de la clé API.
- La compatibilité des dépendances.
- La mémoire GPU disponible.

### 15.3. Échec du démarrage de FastAPI

```bash
tail -n 100 logs/api.log
```

Vérifier l'environnement Python, les dépendances,
la configuration et la disponibilité du port 8000.

### 15.4. Port déjà occupé

```bash
ss -ltnp | grep -E ':(8000|8003)[[:space:]]'
```

Identifier le processus occupant le port avant
d'effectuer toute opération d'arrêt.

### 15.5. Erreur HTTP 401

Vérifier la clé utilisée dans l'en-tête `X-API-Key`
et sa correspondance avec `TRIAGE_API_KEY`.

### 15.6. Erreur HTTP 502

Consulter le journal des interactions afin d'identifier
une éventuelle non-conformité structurelle de la réponse
générée par le modèle.

### 15.7. Erreur HTTP 503

Vérifier :

- La configuration de l'authentification.
- Le fonctionnement du serveur vLLM.
- L'endpoint `/ready`.
- La configuration de `VLLM_BASE_URL`.
- La disponibilité du modèle attendu.

### 15.8. Échec du pipeline CD

Consulter les journaux du workflow GitHub Actions.

Vérifier notamment :

- Que le Pod est démarré.
- Que l'adresse et le port SSH sont corrects.
- Que la clé publique est autorisée.
- Que l'identité SSH du serveur est vérifiée.
- Que les fichiers nécessaires sont présents.
- Que les services peuvent démarrer.

Le workflow peut être relancé manuellement après
correction du problème.

## 16. Limites et perspectives d'amélioration

### 16.1. Limites actuelles

- Déploiement sur une seule instance GPU.
- Dépendance à la disponibilité de l'infrastructure cloud.
- Absence de haute disponibilité.
- Absence de mise à l'échelle automatique.
- Absence de provisionnement automatique du Pod.
- Absence de rollback automatique.
- Interruption temporaire des services lors du redéploiement.
- Absence de supervision centralisée.
- Absence de rotation automatique des journaux.
- Authentification reposant sur des clés API.
- Tests de charge réalisés sur un volume limité.
- Absence d'intégration réelle à un système hospitalier.
- Absence de validation clinique indépendante.

### 16.2. Perspectives

Pour envisager une évolution vers un environnement
de production, plusieurs améliorations sont nécessaires :

- Automatisation du provisionnement de l'infrastructure.
- Versionnement complet des environnements d'exécution.
- Déploiement conteneurisé du moteur d'inférence.
- Mise en place de mécanismes de rollback.
- Supervision des performances et alertes automatiques.
- Centralisation et rotation des journaux.
- Gestion avancée des identités et des autorisations.
- Renforcement de la sécurité réseau.
- Mise en place de politiques de conservation des données.
- Tests de charge à plus grande échelle.
- Évaluation des coûts selon différents scénarios d'utilisation.
- Validation clinique par des professionnels de santé.
- Évaluation réglementaire avant toute utilisation réelle.

## 17. Démonstration et conclusion

Une démonstration vidéo du prototype déployé a été
enregistrée afin de présenter :

- L'infrastructure RunPod.
- L'interface Swagger.
- Les requêtes de triage fictives.
- Les réponses structurées du modèle.
- La journalisation des interactions.
- Le fonctionnement du pipeline CI/CD.

Le déploiement réalisé démontre la possibilité d'exposer
un modèle de langage spécialisé à travers une API REST,
avec un moteur d'inférence GPU, des mécanismes de
validation, une journalisation structurée et un pipeline
de déploiement automatisé.

Le prototype constitue une base expérimentale pour
l'étude d'une future solution d'aide au triage médical.

Il ne doit pas être utilisé pour prendre des décisions
cliniques réelles.