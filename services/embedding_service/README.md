# MaintiDoc Remote Embedding Service

Authenticated FastAPI service hosting:
- **BAAI/bge-m3** (1024-d dense embeddings for text, tables, and figure descriptions)
- **OpenCLIP ViT-B-32** (`laion2b_s34b_b79k`, 512-d embeddings for figure images and text-to-image queries)

## Deploy remotely (Cloud Run, Hugging Face Spaces, RunPod, Modal, or VPS)

Set environment variable:
```bash
export EMBEDDING_SERVICE_API_KEY="your-secret-bearer-token"
```

Run with Docker:
```bash
docker build -t maintidoc-embeddings .
docker run -p 8000:8000 -e EMBEDDING_SERVICE_API_KEY="$EMBEDDING_SERVICE_API_KEY" maintidoc-embeddings
```

Then configure your local `.env`:
```env
EMBEDDING_SERVICE_URL=https://your-deployed-service-url
EMBEDDING_SERVICE_API_KEY=your-secret-bearer-token
```
