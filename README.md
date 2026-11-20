# MaintiDoc — Phase 1

Assistant documentaire multimodal et agentique (Phase 1 du projet MaintiDoc) :
- Extraction PDF structurée via **LlamaIndex** + **PyMuPDF** (passages de texte, tableaux avec en-têtes/lignes, figures et diagrammes vectoriels rendus/recadrés en PNG).
- Indexation vectorielle double espace dans **PostgreSQL + pgvector** :
  - **BAAI/bge-m3** (1024 dimensions) pour les paragraphes, tableaux et descriptions de figures.
  - **OpenCLIP ViT-B-32** (512 dimensions) pour les images de figures et la recherche texte → image.
- Agent **LangChain** avec outils `semantic_search` et `figure_search`, connecté à **Qwen sur Groq Cloud** (`qwen/qwen3.8-27b` par défaut, configurable via `GROQ_MODEL`) pour répondre en français avec citations vérifiables.
- Interface **Streamlit** (`app.py`) avec téléversement PDF, statut d'indexation, réponse sourcée, affichage des figures/tableaux et vue debug des outils.

---

## Architecture

```text
PDF (./attention is all you need.pdf)
  └─► LlamaIndex + PyMuPDF (src/maintidoc/extraction.py)
        ├─ text   ──► BGE-M3 (distant) ──────────────► pgvector: bge_m3_items (1024-d)
        ├─ table  ──► BGE-M3 (distant) ──────────────► pgvector: bge_m3_items (1024-d)
        └─ figure ──► Description + BGE-M3 ──────────► pgvector: bge_m3_items (1024-d)
                  └─► Image PNG + OpenCLIP (distant) ► pgvector: clip_figures (512-d)

Question (FR) ─► Agent LangChain + Qwen (Groq Cloud)
                   ├─ semantic_search (BGE-M3)
                   └─ figure_search   (OpenCLIP + BGE-M3)
                 └─► Réponse en français + citations [item_id | document | page | label]
```

---

## Prérequis et installation

1. **Cloner / ouvrir le dépôt** et installer les dépendances Python :
   ```bash
   python -m pip install -r requirements.txt
   ```

2. **Configurer les variables d'environnement** :
   ```bash
   cp .env.example .env
   ```
   Renseigner dans `.env` (fichier ignoré par Git) :
   - `GROQ_API_KEY` : clé API Groq Cloud.
   - `GROQ_MODEL` : identifiant du modèle Qwen disponible sur votre compte Groq (ex. `qwen/qwen3.8-27b`).
   - `EMBEDDING_SERVICE_URL` et `EMBEDDING_SERVICE_API_KEY` : URL et jeton Bearer du service distant BGE-M3 + OpenCLIP.
   - `DATABASE_URL` : chaîne de connexion PostgreSQL + pgvector (par défaut `postgresql://postgres:postgres@localhost:5433/maintidoc`).

3. **Démarrer PostgreSQL + pgvector (reproductible via Docker)** :
   ```bash
   docker compose up -d
   ```
   Le script [sql/init.sql](sql/init.sql) initialise automatiquement l'extension `vector` et les tables `bge_m3_items` et `clip_figures` avec index HNSW.

4. **Déployer le service distant d'embeddings (BGE-M3 + OpenCLIP)** :
   Aucune inférence de poids locaux n'est exécutée sur le PC de développement. Déployez le service fourni dans [services/embedding_service/](services/embedding_service/README.md) (Cloud Run, Hugging Face Spaces, RunPod, Modal, VPS) avec `EMBEDDING_SERVICE_API_KEY`, puis renseignez `EMBEDDING_SERVICE_URL` et `EMBEDDING_SERVICE_API_KEY` dans `.env`.

---

## Démarrage de l'application Streamlit

```bash
streamlit run app.py
```

---

## Exécution des tests

- **Tests hors-ligne (extraction PDF réelle + fixtures d'embeddings et de stockage)** :
  ```bash
  python -m pytest -v
  ```
- **Inclure les tests live sur Groq (`qwen/qwen3.8-27b`)** :
  ```powershell
  $env:RUN_LIVE_GROQ_TESTS="1"; python -m pytest -v
  ```
