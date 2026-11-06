"""Authenticated remote model service for BAAI/bge-m3 and OpenCLIP embeddings."""

from __future__ import annotations

import base64
import io
import os
import secrets
from functools import lru_cache

import open_clip
import torch
from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from PIL import Image
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

app = FastAPI(title="MaintiDoc Remote Embedding Service", version="1.0.0")
security = HTTPBearer(auto_error=True)

API_KEY = os.getenv("EMBEDDING_SERVICE_API_KEY", "")
BGE_MODEL_NAME = os.getenv("BGE_M3_MODEL", "BAAI/bge-m3")
CLIP_MODEL_NAME = os.getenv("CLIP_MODEL", "ViT-B-32")
CLIP_PRETRAINED = os.getenv("CLIP_PRETRAINED", "laion2b_s34b_b79k")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)) -> None:
    if not API_KEY:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="EMBEDDING_SERVICE_API_KEY is not configured on the server.",
        )
    if not secrets.compare_digest(credentials.credentials, API_KEY):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid bearer token.",
        )


@lru_cache(maxsize=1)
def get_bge_model() -> SentenceTransformer:
    return SentenceTransformer(BGE_MODEL_NAME, device=DEVICE)


@lru_cache(maxsize=1)
def get_clip_bundle():
    model, _, preprocess = open_clip.create_model_and_transforms(
        CLIP_MODEL_NAME, pretrained=CLIP_PRETRAINED, device=DEVICE
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer(CLIP_MODEL_NAME)
    return model, preprocess, tokenizer


class TextEmbedRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=128)


class ImageEmbedRequest(BaseModel):
    images_base64: list[str] = Field(..., min_length=1, max_length=32)


class EmbedResponse(BaseModel):
    embeddings: list[list[float]]
    model: str
    dim: int


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "device": DEVICE, "bge_model": BGE_MODEL_NAME, "clip_model": CLIP_MODEL_NAME}


@app.post("/embed/bge-m3", response_model=EmbedResponse, dependencies=[Depends(verify_token)])
def embed_bge_m3(req: TextEmbedRequest) -> EmbedResponse:
    model = get_bge_model()
    vectors = model.encode(req.texts, normalize_embeddings=True, convert_to_numpy=True)
    return EmbedResponse(
        embeddings=vectors.tolist(),
        model=BGE_MODEL_NAME,
        dim=int(vectors.shape[1]),
    )


@app.post("/embed/clip/text", response_model=EmbedResponse, dependencies=[Depends(verify_token)])
def embed_clip_text(req: TextEmbedRequest) -> EmbedResponse:
    model, _, tokenizer = get_clip_bundle()
    tokens = tokenizer(req.texts).to(DEVICE)
    with torch.no_grad():
        feats = model.encode_text(tokens)
        feats = feats / feats.norm(dim=-1, keepdim=True)
    arr = feats.cpu().numpy()
    return EmbedResponse(
        embeddings=arr.tolist(),
        model=f"{CLIP_MODEL_NAME}/{CLIP_PRETRAINED}",
        dim=int(arr.shape[1]),
    )


@app.post("/embed/clip/image", response_model=EmbedResponse, dependencies=[Depends(verify_token)])
def embed_clip_image(req: ImageEmbedRequest) -> EmbedResponse:
    model, preprocess, _ = get_clip_bundle()
    tensors = []
    for b64 in req.images_base64:
        raw = base64.b64decode(b64)
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        tensors.append(preprocess(img))
    batch = torch.stack(tensors).to(DEVICE)
    with torch.no_grad():
        feats = model.encode_image(batch)
        feats = feats / feats.norm(dim=-1, keepdim=True)
    arr = feats.cpu().numpy()
    return EmbedResponse(
        embeddings=arr.tolist(),
        model=f"{CLIP_MODEL_NAME}/{CLIP_PRETRAINED}",
        dim=int(arr.shape[1]),
    )
