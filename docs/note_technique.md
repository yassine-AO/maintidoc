# Note Technique — MaintiDoc (Phase 1)

## 1. Objectif de la Phase 1
La Phase 1 de **MaintiDoc** vise à livrer un prototype fonctionnel de RAG multimodal et agentique capable d'indexer un document PDF technique, de répondre en français via **Qwen sur Groq Cloud** et d'afficher les sources exactes (document, numéro de page 1-based, tableau ou figure originale).

## 2. Modèles utilisés et hébergement
Conformément aux contraintes d'architecture, **toute inférence de modèles s'exécute à distance** (aucun poids téléchargé ni exécuté sur le poste local) :
- **LLM (génération et routage d'outils)** : `qwen/qwen3.8-27b` hébergé sur **Groq Cloud** (vérifié sur le compte Groq fourni), appelé via `langchain-groq`.
- **Embeddings texte / tableaux / descriptions** : **BAAI/bge-m3** (vecteurs denses normalisés de dimension `1024`), exposé via le service FastAPI authentifié (`services/embedding_service`).
- **Embeddings visuels (figures)** : **OpenCLIP ViT-B-32** (`laion2b_s34b_b79k`, dimension `512`), encodant les images extraites et les requêtes textuelles dans un espace séparé.
- **Descriptions de figures** : basées sur les légendes extraites du PDF (`Figure N: ...`), avec support optionnel d'un modèle vision distant compatible OpenAI (`VISION_API_URL`, `VISION_MODEL`) lorsque configuré.

## 3. Architecture logicielle
1. **Ingestion (`src/maintidoc/extraction.py`)** :
   - Orchestrée avec **LlamaIndex** (`IngestionPipeline` + `SentenceSplitter`) et **PyMuPDF** (`pymupdf`).
   - Séparation explicite en 3 types : `text` (blocs hors tableaux), `table` (en-têtes et lignes formatés en Markdown), et `figure` (rendu haute résolution 200 DPI et recadrage de page pour capturer proprement les diagrammes vectoriels).
   - Identifiants déterministes (`sha256` sur le hash du document, la page, le type et l'index) garantissant l'idempotence lors d'un double téléversement.
2. **Stockage vectoriel (`src/maintidoc/vector_store.py`, `sql/init.sql`)** :
   - **PostgreSQL + pgvector** avec deux tables distinctes : `bge_m3_items` (`vector(1024)`) et `clip_figures` (`vector(512)`), indexées en HNSW cosinus.
   - Requête `ON CONFLICT (item_id) DO UPDATE` éliminant tout doublon en cas de ré-indexation.
3. **Agent LangChain (`src/maintidoc/agent.py`)** :
   - Deux outils exposés : `semantic_search` (espace BGE-M3, filtrable par type) et `figure_search` (espace OpenCLIP texte → image complété par BGE-M3 sur les figures).
   - Consignes strictes : réponse en français uniquement, citations limitées aux `item_id` réellement récupérés, et refus explicite si les preuves ne suffisent pas.
4. **Interface (`app.py`)** :
   - Page Streamlit unique : chargement PDF, statut d'indexation, question/réponse, affichage des tableaux Markdown et images originales des figures citées, et panneau de débogage des appels d'outils.

## 4. Résultats observés sur `attention is all you need.pdf`
- **Extraction réelle** : `25` passages texte, `3` tableaux (`Table 1` p.6, `Table 2` p.8, `Table 3` p.9), `2` figures (`Figure 1` p.3, `Figure 2` p.4).
- **Idempotence** : une double indexation conserve exactement `30` entrées BGE-M3 et `2` entrées CLIP.
- **Tests automatisés (`pytest`)** : les 5 tests (extraction, stabilité des IDs, idempotence, recherche sur les 3 modalités en mode fixture, et 4 questions de bout en bout en direct avec `qwen/qwen3.8-27b` sur Groq) ont tous réussi.

## 5. Limites identifiées (Phase 1)
- **Service distant BGE-M3 / OpenCLIP** : le code du microservice est prêt dans `services/embedding_service/`, mais son déploiement distant (`EMBEDDING_SERVICE_URL`) reste à fournir pour les recherches sémantiques/visuelles réelles en production ; en l'absence d'URL distante, les tests utilisent un client déterministe `FixtureEmbeddingClient`.
- **Base pgvector locale** : Docker Desktop n'était pas démarré sur le poste lors de la validation et l'extension `vector` n'est pas installée sur le PostgreSQL 18 Windows local ; l'exécution de `docker compose up -d` active immédiatement `PgVectorStore`.
- **Modèle vision sur Groq** : le compte Groq utilisé ne dispose pas de modèle vision actif dans la liste des modèles retournés ; les figures s'appuient donc sur leurs légendes PDF tant qu'un endpoint vision externe n'est pas renseigné.
