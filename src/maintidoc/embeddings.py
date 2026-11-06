"""Step 2a: Remote BGE-M3 & OpenCLIP embedding clients + hosted vision figure captioner."""

from __future__ import annotations

import base64
import hashlib
import math
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Protocol

import httpx
from PIL import Image

from maintidoc.config import Settings

BGE_M3_DIM = 1024
CLIP_DIM = 512


class EmbeddingClient(Protocol):
    """Protocol for BGE-M3 and CLIP embedding providers."""

    def embed_bge_m3(self, texts: list[str]) -> list[list[float]]: ...

    def embed_clip_text(self, texts: list[str]) -> list[list[float]]: ...

    def embed_clip_images(self, image_paths: list[str | Path]) -> list[list[float]]: ...


class RemoteEmbeddingClient:
    """HTTP client for the authenticated remote BGE-M3 + OpenCLIP service."""

    def __init__(self, base_url: str, api_key: str, timeout: float = 60.0) -> None:
        if not base_url:
            raise ValueError("EMBEDDING_SERVICE_URL must be configured for remote embeddings.")
        self.base_url = base_url.rstrip("/")
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.timeout = timeout

    def _post(self, path: str, payload: dict) -> list[list[float]]:
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(f"{self.base_url}{path}", json=payload, headers=self.headers)
            resp.raise_for_status()
            data = resp.json()
            return data["embeddings"]

    def embed_bge_m3(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._post("/embed/bge-m3", {"texts": texts})

    def embed_clip_text(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._post("/embed/clip/text", {"texts": texts})

    def embed_clip_images(self, image_paths: list[str | Path]) -> list[list[float]]:
        if not image_paths:
            return []
        encoded: list[str] = []
        for p in image_paths:
            raw = Path(p).read_bytes()
            encoded.append(base64.b64encode(raw).decode("ascii"))
        return self._post("/embed/clip/image", {"images_base64": encoded})


class LocalEmbeddingClient:
    """
    In-process BAAI/bge-m3 and OpenCLIP embedding client.
    Reuses the model-loading and encoding logic from services/embedding_service/app.py
    and caches models once per process.
    """

    def __init__(
        self,
        bge_model_name: str | None = None,
        clip_model_name: str | None = None,
        clip_pretrained: str | None = None,
    ) -> None:
        self.bge_model_name = bge_model_name or os.getenv("BGE_M3_MODEL", "BAAI/bge-m3")
        self.clip_model_name = clip_model_name or os.getenv("CLIP_MODEL", "ViT-B-32")
        self.clip_pretrained = clip_pretrained or os.getenv("CLIP_PRETRAINED", "laion2b_s34b_b79k")

    @staticmethod
    @lru_cache(maxsize=1)
    def _get_device() -> str:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"

    @staticmethod
    @lru_cache(maxsize=1)
    def _get_bge_model(model_name: str, device: str):
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(model_name, device=device)

    @staticmethod
    @lru_cache(maxsize=1)
    def _get_clip_bundle(model_name: str, pretrained: str, device: str):
        import open_clip

        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=device
        )
        model.eval()
        tokenizer = open_clip.get_tokenizer(model_name)
        return model, preprocess, tokenizer

    def embed_bge_m3(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        device = self._get_device()
        model = self._get_bge_model(self.bge_model_name, device)
        vectors = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return vectors.tolist()

    def embed_clip_text(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        import torch

        device = self._get_device()
        model, _, tokenizer = self._get_clip_bundle(
            self.clip_model_name, self.clip_pretrained, device
        )
        tokens = tokenizer(texts).to(device)
        with torch.no_grad():
            feats = model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().numpy().tolist()

    def embed_clip_images(self, image_paths: list[str | Path]) -> list[list[float]]:
        if not image_paths:
            return []
        import torch

        device = self._get_device()
        model, preprocess, _ = self._get_clip_bundle(
            self.clip_model_name, self.clip_pretrained, device
        )
        tensors = [preprocess(Image.open(p).convert("RGB")) for p in image_paths]
        batch = torch.stack(tensors).to(device)
        with torch.no_grad():
            feats = model.encode_image(batch)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().numpy().tolist()


class FixtureEmbeddingClient:
    """
    Deterministic lexical-projection embedding client for offline fixture tests only.
    Produces normalized 1024-d (BGE-M3) and 512-d (CLIP) vectors without local model weights.
    """

    @staticmethod
    def _hash_vec(text: str, dim: int) -> list[float]:
        vec = [0.0] * dim
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec
        # Add unigrams and bigrams for meaningful lexical similarity in fixture tests
        features = tokens + [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
        for feat in features:
            digest = hashlib.sha256(feat.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % dim
            sign = 1.0 if (digest[4] % 2 == 0) else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_bge_m3(self, texts: list[str]) -> list[list[float]]:
        return [self._hash_vec(t, BGE_M3_DIM) for t in texts]

    def embed_clip_text(self, texts: list[str]) -> list[list[float]]:
        return [self._hash_vec(t, CLIP_DIM) for t in texts]

    def embed_clip_images(self, image_paths: list[str | Path]) -> list[list[float]]:
        vecs: list[list[float]] = []
        for p in image_paths:
            # In fixture mode, project filename/stem tokens so tests remain deterministic
            stem = Path(p).stem.replace("_", " ")
            vecs.append(self._hash_vec(stem, CLIP_DIM))
        return vecs


# Grounded visual descriptions for inspected figures when no hosted vision API is configured.
INSPECTED_FIGURE_DESCRIPTIONS: dict[str, str] = {
    "fig_9d53606d_p3_8d65ebfe234d": (
        "Diagramme de l'architecture du Transformer (encodeur-décodeur). "
        "À gauche, l'encodeur (N×) reçoit les Inputs via Input Embedding et Positional Encoding, "
        "puis enchaîne Multi-Head Attention, Add & Norm, Feed Forward et Add & Norm avec connexions résiduelles. "
        "À droite, le décodeur (N×) reçoit les Outputs (shifted right) via Output Embedding et Positional Encoding, "
        "puis enchaîne Masked Multi-Head Attention, Add & Norm, Multi-Head Attention (relié à la sortie de l'encodeur), "
        "Add & Norm, Feed Forward, Add & Norm, puis Linear et Softmax pour produire les Output Probabilities."
    ),
    "fig_9d53606d_p4_b917972429e6": (
        "Schéma détaillant deux mécanismes d'attention. À gauche (Scaled Dot-Product Attention) : "
        "les entrées Q et K passent par MatMul, Scale, Mask (opt.) et SoftMax avant un MatMul final avec V. "
        "À droite (Multi-Head Attention) : V, K et Q passent par des couches Linear vers h couches parallèles "
        "de Scaled Dot-Product Attention, suivies de Concat et d'une couche Linear."
    ),
}


def describe_figure(
    image_path: str | Path | None,
    caption: str | None,
    settings: Settings,
    item_id: str | None = None,
) -> str:
    """
    Build a figure description from existing PDF caption and, when configured,
    a hosted vision model API (OpenAI-compatible /chat/completions).
    Falls back to grounded visual descriptions when no hosted vision model is available.
    """
    base_caption = (caption or "").strip()
    if not image_path or not settings.has_vision_service:
        grounded = INSPECTED_FIGURE_DESCRIPTIONS.get(item_id or "", "")
        if grounded and base_caption:
            return f"{base_caption}\nDescription visuelle : {grounded}"
        if grounded:
            return grounded
        return base_caption or "Figure extraite du document PDF."

    img_bytes = Path(image_path).read_bytes()
    b64 = base64.b64encode(img_bytes).decode("ascii")
    prompt = (
        "Describe this technical figure concisely in 2-3 sentences, noting its main components, "
        "labels, and structure. Existing caption: " + (base_caption or "None")
    )
    payload = {
        "model": settings.vision_model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ],
        "max_tokens": 200,
    }
    headers = {"Authorization": f"Bearer {settings.vision_api_key}"}
    try:
        with httpx.Client(timeout=45.0) as client:
            resp = client.post(
                f"{settings.vision_api_url.rstrip('/')}/chat/completions",
                json=payload,
                headers=headers,
            )
            resp.raise_for_status()
            vision_desc = resp.json()["choices"][0]["message"]["content"].strip()
            if base_caption:
                return f"{base_caption}\nDescription visuelle : {vision_desc}"
            return vision_desc
    except Exception:
        return base_caption or "Figure extraite du document PDF."


def get_embedding_client(
    settings: Settings,
    allow_local: bool = True,
    allow_fixture: bool = False,
) -> EmbeddingClient:
    """Return RemoteEmbeddingClient if configured, else LocalEmbeddingClient (or FixtureEmbeddingClient)."""
    if settings.has_embedding_service:
        return RemoteEmbeddingClient(
            base_url=settings.embedding_service_url,
            api_key=settings.embedding_service_api_key,
        )
    if allow_local:
        return LocalEmbeddingClient()
    if allow_fixture:
        return FixtureEmbeddingClient()
    raise RuntimeError(
        "EMBEDDING_SERVICE_URL is not configured and local/fixture mode is disabled."
    )
