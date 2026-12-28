# Protection des données et démarche RGPD

## 1. Contexte et finalité

Ce projet constitue une preuve de concept (PoC) visant à développer
un modèle d'aide au triage médical à partir de corpus médicaux
préexistants, en français et en anglais.

Le système n'est pas destiné à une utilisation clinique réelle
sans validation médicale, technique et réglementaire complémentaire.

## 2. Provenance des données

Les données proviennent de quatre corpus :

- MediQAl
- FrenchMedMCQA
- MedQuAD
- UltraMedical-Preference

Les sources, licences et informations de provenance sont
documentées dans le fichier `dataset_sources.md`.

L'accessibilité publique des corpus ne garantit pas l'absence
de données personnelles ni leur libre réutilisation.

## 3. Minimisation des données

Seules les informations pertinentes pour les objectifs du projet
sont sélectionnées.

Les informations médicales nécessaires à la compréhension des
situations cliniques sont préservées, notamment les symptômes,
les antécédents et les paramètres vitaux lorsqu'ils sont disponibles.

Les identifiants personnels détectés et qualifiés pour le masquage
sont remplacés par le marqueur `[ANONYMIZED]`.

## 4. Méthode de désidentification

Le traitement repose sur une approche hybride :

- Presidio pour la détection des entités personnelles ;
- spaCy pour le traitement linguistique français et anglais ;
- des expressions régulières complémentaires ;
- des règles contextuelles de qualification ;
- la propagation locale des noms identifiés ;
- la fusion des segments de masquage superposés.

Trois décisions sont possibles :

- `mask` : information sélectionnée pour le masquage ;
- `keep` : information conservée ;
- `review` : information incertaine nécessitant une qualification
  complémentaire.

Le traitement est réalisé localement, sans transmission des textes
bruts à une API externe pendant cette phase.

## 5. Expérimentations

Plusieurs approches ont été étudiées :

- masquage automatique des entités détectées ;
- qualification contextuelle des détections ;
- qualification par un LLM local via Ollama.

Le masquage automatique présentait un risque de suppression
excessive d'informations médicales.

L'approche par LLM local n'a pas été retenue en raison de son coût
de calcul et de ses erreurs de qualification.

La méthode hybride a finalement été retenue pour sa reproductibilité,
sa maintenabilité et son compromis entre protection des données
et préservation du contenu médical.

## 6. Résultats de la désidentification initiale

- Exemples SFT : 5472
- Exemples DPO : 1787
- Détections totales : 14318
- Détections sélectionnées pour le masquage : 825
- Détections conservées : 2189
- Détections incertaines : 11304

Les nombres de détections ne correspondent pas nécessairement
au nombre de segments effectivement masqués, en raison des
chevauchements possibles.

Les statistiques détaillées sont disponibles dans :

- `reports/data/anonymization_summary.csv`
- `reports/data/pii_detections_summary.csv`

## 7. Contrôle qualité

Les contrôles mis en place portent sur :

- la conservation du nombre d'exemples ;
- la conservation des identifiants techniques ;
- la comparaison des textes avant et après masquage ;
- l'intégrité des paires de préférences DPO ;
- l'échantillonnage des documents non modifiés.

## 8. Sécurité et confidentialité

Les mesures de sécurité retenues pour la suite du projet sont :

- exclusion des données brutes du dépôt Git ;
- absence de données personnelles dans les rapports d'audit ;
- suppression des sorties sensibles des notebooks avant publication ;
- stockage des clés API dans des variables d'environnement ;
- évaluation du risque résiduel avant tout transfert externe.

## 9. Limites et risque résiduel

La détection automatique peut produire des faux positifs et
des faux négatifs.

Les occurrences classées `review` restent incertaines et ne sont
pas automatiquement masquées.

Les contrôles qualitatifs ne constituent pas une garantie
d'anonymisation exhaustive.

En conséquence, les corpus traités doivent être considérés comme
des corpus désidentifiés, potentiellement encore soumis au RGPD.

Avant toute transmission externe, une qualification complémentaire
des risques d'identification est nécessaire.

Dans le cadre d'un déploiement hospitalier réel, la base légale
du traitement, les conditions applicables aux données de santé,
la durée de conservation, les droits des personnes et la nécessité
d'une analyse d'impact (AIPD) devront être étudiés avec le DPO
de l'établissement.

## 10. Principes réglementaires pris en compte

- Article 5 du RGPD : principes relatifs au traitement.
- Article 9 : traitement des catégories particulières de données.
- Article 25 : protection des données dès la conception.
- Article 32 : sécurité du traitement.
- Article 35 : analyse d'impact relative à la protection des données.

Cette documentation décrit les mesures techniques et les limites
du PoC. Elle ne constitue pas une certification de conformité RGPD.

## 11. Renforcement de la désidentification

Des traitements complémentaires ont été réalisés sur
les exemples présentant des détections incertaines.

### Corpus SFT

- Candidats initiaux : 5 472.
- Exemples modifiés lors du renforcement : 3 014.
- Masquages complémentaires : 7 305.
- Exemples exclus avant annotation : 87.
- Exemples transmis pour annotation : 5 385.
- Exemples retenus dans le corpus final : 4 738.

### Corpus DPO

- Candidats après nettoyage initial : 1 787.
- Exemples modifiés lors du renforcement : 1 109.
- Masquages complémentaires : 3 997.
- Exemples présentant des détections résiduelles : 25.
- Exemples retenus dans le corpus final : 1 752.

Des exclusions complémentaires ont été réalisées
par précaution après les contrôles qualitatifs.

Ces traitements réduisent les risques d'identification
sans garantir une anonymisation exhaustive.

## 12. Annotation assistée par une API externe

L'annotation du corpus SFT a été réalisée à l'aide
de l'API Mistral.

Le modèle utilisé est `mistral-large-4-0`, avec
la version 2.1 du protocole d'annotation.

La désidentification et les exclusions préalables
ont été réalisées localement avant la transmission
des exemples retenus.

Les traitements d'annotation ont porté sur 5 385
situations médicales préparées.

Les mesures techniques comprennent :

- Le masquage préalable des identifiants détectés.
- L'exclusion des exemples signalés lors des contrôles.
- Le stockage de la clé API dans un fichier d'environnement.
- La sauvegarde progressive des annotations.
- La traçabilité des paramètres d'annotation.

La désidentification automatique ne permet toutefois
pas de garantir l'absence de données personnelles
résiduelles dans les textes transmis.

La conformité juridique de cette transmission,
les conditions contractuelles du fournisseur,
la conservation des données et les éventuels transferts
internationaux nécessitent une vérification complémentaire.

Les mesures techniques mises en œuvre ne constituent
pas à elles seules une autorisation réglementaire
de traitement ou de transmission.

Aucun appel à une API externe n'a été réalisé pour
réannoter les préférences DPO finales.

## 13. Conservation et versionnement

Les corpus finaux sont enregistrés au format JSONL
et identifiés par la version 1.0.1.

Les fichiers médicaux bruts, intermédiaires et finaux
sont exclus du dépôt Git.

Un manifeste permet de conserver :

- Les chemins relatifs des fichiers.
- Le nombre d'exemples.
- La taille des fichiers.
- Les empreintes SHA-256.
- La version des corpus.

Les métadonnées médicales détaillées sont conservées
localement et séparément des données d'entraînement.

Les sorties sensibles des notebooks doivent être
supprimées avant leur publication.

## 14. Jeu d'évaluation synthétique

Le jeu d'évaluation comprend 24 situations cliniques
fictives créées spécifiquement pour le PoC.

Il ne contient pas volontairement de données relatives
à des patients réels.

Les références sont synthétiques et ne constituent
pas des annotations médicales validées.

## 15. Conclusion

La démarche mise en œuvre repose sur la minimisation,
la désidentification, la traçabilité et la limitation
de la diffusion des données.

Les corpus restent expérimentaux et doivent être
considérés comme potentiellement soumis au RGPD
en présence d'un risque résiduel d'identification.

Cette documentation ne constitue ni une certification
de conformité RGPD ni une validation clinique.