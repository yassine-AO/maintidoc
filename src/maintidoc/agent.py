"""Step 3: LangChain tools (semantic_search, figure_search) + Qwen on Groq Cloud agent."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq

from maintidoc.config import Settings
from maintidoc.embeddings import EmbeddingClient
from maintidoc.pipeline import retrieve_bge, retrieve_figures_clip
from maintidoc.vector_store import SearchHit, VectorStore

SYSTEM_PROMPT = """Tu es MaintiDoc, un assistant documentaire technique.
Tu dois répondre UNIQUEMENT en français et UNIQUEMENT à partir des éléments récupérés par tes outils de recherche (`semantic_search` et `figure_search`).

Règles strictes :
1. Choisis le ou les outils pertinents selon la question :
   - Utilise `semantic_search` pour les questions portant sur le texte, les définitions, les paramètres, ou les tableaux (valeurs, métriques, comparaisons).
   - Utilise `figure_search` pour les questions portant sur un schéma, une figure, une architecture visuelle ou un diagramme. Tu peux aussi combiner les deux outils si nécessaire.
2. Cite UNIQUEMENT les sources réellement retournées par les outils, au format : `[item_id | document | page X | label]` (omets `label` s'il est absent).
3. Si les résultats récupérés ne contiennent pas l'information demandée ou ne permettent pas de répondre avec certitude, dis clairement en français que les documents indexés ne contiennent pas cette information. N'invente jamais de faits ni de citations.
4. Sois précis, clair et concis.
"""

THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


@dataclass
class ToolTrace:
    """Record of a tool invocation for the debug view."""

    tool_name: str
    args: dict[str, Any]
    hits: list[SearchHit]


@dataclass
class AgentResponse:
    """Structured answer with cited hits and tool debug traces."""

    answer: str
    retrieved_hits: list[SearchHit] = field(default_factory=list)
    tool_traces: list[ToolTrace] = field(default_factory=list)


def _format_hits_for_llm(hits: list[SearchHit]) -> str:
    if not hits:
        return "Aucun résultat trouvé."
    blocks: list[str] = []
    for h in hits:
        label_part = f" | {h.label}" if h.label else ""
        header = f"[{h.item_id} | {h.filename} | page {h.page_number}{label_part} | type={h.content_type} | score={h.score:.3f}]"
        blocks.append(f"{header}\n{h.content}")
    return "\n\n---\n\n".join(blocks)


def build_search_tools(embedder: EmbeddingClient, store: VectorStore, traces: list[ToolTrace]):
    """Create LangChain tools bound to the active embedder and vector store."""

    @tool
    def semantic_search(query: str, content_type: str = "all") -> str:
        """
        Recherche sémantique BGE-M3 sur les paragraphes, tableaux et descriptions de figures.
        Paramètre `content_type`: 'all', 'text', 'table', ou 'figure'.
        Utilise cet outil pour toute question sur le texte, les données de tableaux ou les descriptions.
        """
        types = None if content_type == "all" else [content_type]
        hits = retrieve_bge(query=query, embedder=embedder, store=store, top_k=5, content_types=types)
        traces.append(ToolTrace(tool_name="semantic_search", args={"query": query, "content_type": content_type}, hits=hits))
        return _format_hits_for_llm(hits)

    @tool
    def figure_search(query: str) -> str:
        """
        Recherche multimodale OpenCLIP (texte -> image) sur les figures et schémas extraits du PDF,
        complétée par les descriptions de figures.
        Utilise cet outil lorsque la question porte sur une figure, un diagramme ou une architecture visuelle.
        """
        clip_hits = retrieve_figures_clip(query=query, embedder=embedder, store=store, top_k=3)
        bge_fig_hits = retrieve_bge(
            query=query, embedder=embedder, store=store, top_k=3, content_types=["figure"]
        )
        # Merge preserving unique item_id, prioritizing CLIP hits
        seen: set[str] = set()
        merged: list[SearchHit] = []
        for h in clip_hits + bge_fig_hits:
            if h.item_id not in seen:
                seen.add(h.item_id)
                merged.append(h)
        traces.append(ToolTrace(tool_name="figure_search", args={"query": query}, hits=merged))
        return _format_hits_for_llm(merged)

    return [semantic_search, figure_search]


def run_agent_query(
    question: str,
    settings: Settings,
    embedder: EmbeddingClient,
    store: VectorStore,
    llm: Any | None = None,
    max_steps: int = 4,
) -> AgentResponse:
    """Run the LangChain tool-calling agent with Qwen on Groq Cloud."""
    traces: list[ToolTrace] = []
    tools = build_search_tools(embedder, store, traces)
    tool_map = {t.name: t for t in tools}

    if llm is None:
        if not settings.has_groq:
            raise RuntimeError("GROQ_API_KEY is not configured.")
        llm = ChatGroq(
            api_key=settings.groq_api_key,
            model=settings.groq_model,
            temperature=0.1,
        )

    llm_with_tools = llm.bind_tools(tools)
    messages: list[Any] = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=question),
    ]

    final_text = ""
    for _ in range(max_steps):
        ai_msg = llm_with_tools.invoke(messages)
        messages.append(ai_msg)
        tool_calls = getattr(ai_msg, "tool_calls", None) or []
        if not tool_calls:
            final_text = str(ai_msg.content or "")
            break
        for tc in tool_calls:
            name = tc["name"]
            args = tc.get("args", {})
            tool_fn = tool_map.get(name)
            result_str = tool_fn.invoke(args) if tool_fn else f"Outil inconnu: {name}"
            messages.append(ToolMessage(content=result_str, tool_call_id=tc["id"]))
    else:
        # Force a final grounded response if max tool steps were reached
        ai_msg = llm.invoke(messages)
        final_text = str(ai_msg.content or "")

    clean_answer = THINK_TAG_RE.sub("", final_text).strip()

    # Deduplicate retrieved hits in order of appearance
    seen_ids: set[str] = set()
    unique_hits: list[SearchHit] = []
    for trace in traces:
        for h in trace.hits:
            if h.item_id not in seen_ids:
                seen_ids.add(h.item_id)
                unique_hits.append(h)

    return AgentResponse(
        answer=clean_answer,
        retrieved_hits=unique_hits,
        tool_traces=traces,
    )
