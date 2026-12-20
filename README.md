# RAG documentaire — prototype de révision

**Reconstitution pédagogique préparée le 20 décembre 2026 avec assistance IA.**  
Inspirée des notions du TP de M1 « Vector databases – RAG pipeline » (Université de Tours, mars 2026). Ce dépôt contient un nouveau prototype d'entraînement, **pas** le dépôt enseignant ni le code remis en 2026. Le corpus de démonstration a été rédigé pour cet exercice ; aucune donnée d'entretien ou donnée universitaire interne n'est utilisée.

## Architecture

```mermaid
flowchart LR
    A[Corpus JSON] --> B[Découpage des textes]
    B --> C[Encodage vectoriel]
    C --> D[Recherche cosinus en mémoire ou PostgreSQL]
    Q[Question] --> C
    D --> E[Passages et identifiants de sources]
    E --> F[Réponse extractive locale]
    E --> G[Génération LLM facultative]
```

- Chargement, découpage avec chevauchement et identifiants stables de passages.
- Base de référence hors ligne : encodage lexical TF-IDF par hachage déterministe en 768 dimensions ; il ne s'agit pas d'embeddings neuronaux.
- Recherche par similarité cosinus et abstention si la question est insuffisamment couverte par le vocabulaire du corpus ou si le score minimum n'est pas atteint.
- Réponse extractive (sans LLM) avec passages et scores de similarité.
- Extensions facultatives : modèle de phrase AllenAI SPECTER, PostgreSQL/pgvector, index HNSW et génération par API compatible OpenAI. Le backend PostgreSQL demande une recherche exacte pour les vérifications reproductibles ; l'index HNSW est créé pour permettre de futurs essais approximatifs.
- Vérification minimale des identifiants de citation d'une réponse générée ; ce contrôle ne garantit pas la véracité de chaque affirmation.

## Démarrage rapide — Python 3.10+

Depuis ce répertoire, sans dépendance supplémentaire et sans appel externe :

```bash
python rag.py ask "Combien de dimensions possède le modèle SPECTER ?"
python rag.py evaluate
python -m unittest discover -s tests -v
```

La commande affiche une réponse accompagnée du passage, de son identifiant et d'un score de pertinence. Exemple abrégé : le document « Représentation vectorielle » contient la réponse « 768 dimensions » et la citation `[embedding-1]`.

Questions hors corpus :

```bash
python rag.py ask "Quel est le nom du satellite de Neptune Triton ?"
```

Le prototype indique qu'il ne dispose pas de suffisamment d'informations, sans inventer une réponse.

## Résultats vérifiés le 20 décembre 2026

| Vérification locale | Résultat |
| --- | ---: |
| Tests unitaires (découpage, encodage, recherche, citations, abstention) | 8/8 |
| Questions documentaires : premier passage classé correct | 6/6 |
| Question hors corpus : abstention | 1/1 |

Ces résultats portent sur **six documents pédagogiques et sept questions de démonstration**. Ils vérifient le fonctionnement de ce prototype, et ne constituent pas une mesure de performance sur un jeu de données public indépendant. L'API LLM, le modèle neuronal et le serveur PostgreSQL n'ont pas été exécutés dans cet environnement.

## Options avancées (nécessitent un environnement approprié)

### Embeddings neuronaux (SPECTER)

```bash
python -m pip install -r requirements-semantic.txt
python rag.py --semantic ask "Que mesure le DER en diarisation de la parole ?"
```

Le téléchargement des poids du modèle nécessite une connexion et les ressources adaptées. Ce modèle est surtout orienté vers les documents scientifiques en anglais ; la qualité des questions françaises n'est pas garantie.

### PostgreSQL / pgvector

Installer les dépendances, disposer d'un serveur PostgreSQL doté de l'extension pgvector et autoriser la création de l'extension et des objets dans une base de test dédiée. Définir la variable d'environnement `PG_DSN` avec sa propre chaîne de connexion (ne jamais la partager ni la commiter).

```bash
python -m pip install -r requirements-postgres.txt
python rag.py --backend postgres ask "Quel index HNSW utiliser ?"
```

Le store utilise une collection identifiée par l'empreinte du corpus et de l'encodeur, afin de ne pas mélanger les index des différents corpus. Le guide de [pgvector](https://github.com/pgvector/pgvector) et celui de [pgvector-python](https://github.com/pgvector/pgvector-python) documentent les extensions et adaptateurs.

### Réponse générative (facultative)

Fournir `OPENAI_BASE_URL` (par exemple l'URL de base d'un serveur compatible de confiance), `OPENAI_MODEL` et, si nécessaire, `OPENAI_API_KEY` dans l'environnement local.

```bash
python rag.py ask "Explique le DER" --llm
```

Ce mode transmet uniquement la question et les passages récupérés au service configuré. Ne jamais utiliser un corpus confidentiel sans autorisation. Sans clé ni serveur, le mode extractif local reste entièrement fonctionnel.

## Structure

| Fichier | Fonction |
| --- | --- |
| [rag.py](rag.py) | Découpage, encodage, recherche, réponse, CLI, évaluation |
| [pg_store.py](pg_store.py) | Stockage vectoriel PostgreSQL facultatif |
| [data/corpus.json](data/corpus.json) | Petit corpus pédagogique créé pour la démonstration |
| [data/evaluation.json](data/evaluation.json) | Questions et sources attendues |
| [tests/test_rag.py](tests/test_rag.py) | Vérifications reproductibles |

## Points à expliquer avant présentation

Le mode hors ligne est un moteur de recherche par vecteurs lexicaux, pas un LLM entraîné ni une preuve d'achèvement du TP historique. La génération n'est activée qu'avec `--llm`. Une évolution utile serait d'évaluer Recall@k, MRR et les hallucinations sur un corpus plus large et de comparer SPECTER, BM25 et d'autres modèles multilingues.
