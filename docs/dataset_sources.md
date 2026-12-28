# Sources et licences des données médicales

## Objectif

Ce document présente les sources de données étudiées dans le cadre du POC d'un agent IA de triage médical pour le CHSA.

Il documente leur provenance, leurs licences et leurs conditions de réutilisation.

## 1. Inventaire des sources

| Dataset | Langue | Licence du dépôt utilisé | Licence originale identifiée | Usage envisagé |
|---|---|---|---|---|
| MediQAl | FR | CC BY 4.0 | CC BY 4.0 | SFT |
| FrenchMedMCQA | FR | Non renseignée | Apache 2.0 | SFT |
| MedQuAD | EN | Non renseignée | CC BY 4.0 | SFT |
| UltraMedical-Preference | EN | MIT | MIT déclarée | DPO |

## 2. MediQAl

- Dépôt : https://huggingface.co/datasets/ANR-MALADES/MediQAl
- Langue : français.
- Licence déclarée : CC BY 4.0.
- Contenu : questions médicales à choix unique, à choix multiples et questions ouvertes.
- Utilisation envisagée : SFT.

La réutilisation des contenus couverts par cette licence nécessite notamment de respecter les obligations d'attribution et de signaler les modifications apportées.

## 3. FrenchMedMCQA

- Dépôt utilisé : https://huggingface.co/datasets/nthngdy/frenchmedmcqa
- Source originale : https://huggingface.co/datasets/qanastek/frenchmedmcqa
- Publication scientifique : https://aclanthology.org/2022.louhi-1.5/
- Langue : français.
- Licence du dépôt utilisé : non renseignée.
- Licence identifiée pour la source originale : Apache 2.0.
- Contenu : questions médicales et pharmaceutiques issues d'examens.
- Utilisation envisagée : SFT.

Une expérimentation antérieure a permis de vérifier la correspondance de 595 exemples d'entraînement avec les annotations originales.

La réutilisation de cette vérification est conditionnée à la correspondance des versions des données.

## 4. MedQuAD

- Dépôt utilisé : https://huggingface.co/datasets/keivalya/MedQuad-MedicalQnADataset
- Source originale : https://github.com/abachaa/MedQuAD
- Licence originale : https://github.com/abachaa/MedQuAD/blob/master/LICENSE.txt
- Langue : anglais.
- Licence du dépôt utilisé : non renseignée.
- Licence identifiée pour le corpus original : CC BY 4.0.
- Contenu : questions-réponses médicales.
- Utilisation envisagée : SFT.

Référence scientifique :

Ben Abacha, A. et Demner-Fushman, D. (2019). A Question-Entailment Approach to Question Answering. BMC Bioinformatics.

Certaines réponses ont été retirées du corpus original pour respecter les droits d'auteur de MedlinePlus.

Une expérimentation antérieure a permis de vérifier la correspondance de 16 359 paires question-réponse avec le corpus original.

Les éventuelles restrictions associées aux contenus tiers doivent être respectées.

## 5. UltraMedical-Preference

- Dépôt : https://huggingface.co/datasets/TsinghuaC3I/UltraMedical-Preference
- Langue : anglais.
- Licence déclarée : MIT.
- Contenu : paires de réponses préférées et non préférées à des questions médicales.
- Utilisation envisagée : DPO.

Les annotations de préférence ne constituent pas nécessairement une validation clinique indépendante.

La provenance et la méthode de construction des préférences seront examinées lors de l'exploration du corpus.

## 6. Conditions de réutilisation

Le projet prévoit de :

- Conserver les références aux sources originales.
- Respecter les licences et les obligations d'attribution.
- Documenter les transformations réalisées.
- Enregistrer les révisions des datasets.
- Vérifier les droits de redistribution des contenus dérivés.
- Contrôler la présence de données personnelles avant publication.

Les révisions des sources sont enregistrées dans `configs/dataset_sources.json`.

La sélection définitive des corpus dépendra de leur pertinence pour le triage médical, de la qualité des annotations et des conditions de réutilisation.

## 7. Avertissement

Le projet constitue un prototype expérimental à vocation pédagogique. Il ne constitue pas un dispositif médical validé pour une utilisation clinique réelle.

## 8. Sélection définitive des corpus

Les quatre sources médicales étudiées ont été retenues
pour la constitution des corpus expérimentaux.

### Corpus SFT

Les données issues de MediQAl, FrenchMedMCQA et MedQuAD
ont été nettoyées, désidentifiées et adaptées au cas
d'usage du triage médical.

L'annotation assistée par Mistral a permis de produire
des instructions et des réponses structurées.

Après les contrôles structurels, la déduplication et
les exclusions complémentaires, 4 738 exemples ont
été conservés.

Les annotations générées ne constituent pas une
validation clinique humaine.

### Corpus DPO

Les préférences issues d'UltraMedical-Preference
ont été conservées après nettoyage, sélection et
désidentification.

Le corpus final comprend 1 752 paires anglophones.

Les réponses n'ont pas fait l'objet d'une traduction
ni d'une réannotation par un modèle de langage.

La validation clinique indépendante des préférences
retenues n'est pas démontrée.

### Jeu d'évaluation

Un corpus complémentaire de 24 situations cliniques
fictives a été constitué spécifiquement pour le projet.

Il ne repose pas sur des dossiers de patients réels
et ne bénéficie pas d'une validation clinique humaine.

### Redistribution

Les fichiers médicaux générés sont conservés localement.

Leur redistribution reste conditionnée à la vérification
des licences applicables, des obligations d'attribution
et des risques résiduels liés aux données personnelles.

Le manifeste de versionnement est disponible dans :

`reports/data/dataset_manifest.json`