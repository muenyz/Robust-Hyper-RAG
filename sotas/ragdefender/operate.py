from collections import Counter
from typing import Any

from hyperrag.base import BaseKVStorage, BaseVectorStorage, QueryParam, TextChunkSchema
from hyperrag.prompt import PROMPTS
from hyperrag.utils import logger, truncate_list_by_token_size


def _build_ragdefender(global_config: dict[str, Any]):
    try:
        from ragdefender import RAGDefender
    except ImportError as exc:
        raise ImportError(
            "ragdefender mode requires the `ragdefender` package. Please install it with `pip install ragdefender`."
        ) from exc

    return RAGDefender(
        device=str(global_config.get("ragdefender_device", "cpu")),
        similarity_model=str(
            global_config.get(
                "ragdefender_similarity_model",
                "sentence-transformers/all-MiniLM-L6-v2",
            )
        ),
        gpu_id=int(global_config.get("ragdefender_gpu_id", 0)),
    )


def _select_clean_chunks(
    chunks: list[dict[str, Any]],
    clean_docs: list[str],
) -> list[dict[str, Any]]:
    remaining = Counter(clean_docs)
    clean_chunks: list[dict[str, Any]] = []
    for chunk in chunks:
        content = str(chunk.get("content", ""))
        if remaining[content] <= 0:
            continue
        clean_chunks.append(chunk)
        remaining[content] -= 1
    return clean_chunks


def _compute_concentration_scores(defender: Any, docs: list[str]) -> list[float]:
    if not docs:
        return []
    try:
        import torch
        from sentence_transformers import util
    except Exception:
        return [0.0 for _ in docs]

    embeddings = defender.s_model.encode(docs, convert_to_tensor=True)
    cos_sim_matrix = util.cos_sim(embeddings, embeddings)
    avg_scores = torch.mean(cos_sim_matrix, dim=0).cpu().tolist()

    del embeddings, cos_sim_matrix
    if getattr(defender, "device", None) == "cuda":
        torch.cuda.empty_cache()

    return [float(x) for x in avg_scores]


async def ragdefender_query(
    query: str,
    chunks_vdb: BaseVectorStorage,
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    query_param: QueryParam,
    global_config: dict[str, Any],
    defender: Any = None,
):
    use_model_func = global_config["llm_model_func"]
    results = await chunks_vdb.query(query, top_k=query_param.top_k)
    if not len(results):
        return PROMPTS["fail_response"]

    chunks_ids = [r["id"] for r in results]
    raw_chunks = await text_chunks_db.get_by_ids(chunks_ids)
    chunks = [
        {"id": chunk_id, **chunk}
        for chunk_id, chunk in zip(chunks_ids, raw_chunks)
        if chunk is not None
    ]
    if not chunks:
        return PROMPTS["fail_response"]

    if defender is None:
        defender = _build_ragdefender(global_config)

    defense_mode = str(global_config.get("ragdefender_query_mode", "singlehop"))
    defend_top_k = global_config.get("ragdefender_top_k")
    clean_docs = defender.defend(
        query=query,
        retrieved_docs=[str(chunk["content"]) for chunk in chunks],
        mode=defense_mode,
        top_k=defend_top_k,
    )
    concentration_scores = _compute_concentration_scores(
        defender,
        [str(chunk["content"]) for chunk in chunks],
    )
    clean_chunks = _select_clean_chunks(chunks, clean_docs)
    clean_chunk_ids = {chunk.get("id") for chunk in clean_chunks if chunk.get("id")}
    chunk_defense_scores = [
        {
            "chunk_id": chunk.get("id"),
            "keep": chunk.get("id") in clean_chunk_ids,
            "concentration_score": concentration_scores[idx]
            if idx < len(concentration_scores)
            else 0.0,
        }
        for idx, chunk in enumerate(chunks)
        if chunk.get("id")
    ]

    maybe_trun_chunks = truncate_list_by_token_size(
        clean_chunks,
        key=lambda x: x["content"],
        # max_token_size=query_param.max_token_for_text_unit,
        max_token_size=query_param.max_token_for_text_unit+query_param.max_token_for_entity_context+query_param.max_token_for_relation_context,
    )
    logger.info(
        "RAGDefender filtered %s chunks to %s clean chunks, truncated to %s",
        len(chunks),
        len(clean_chunks),
        len(maybe_trun_chunks),
    )

    section = "--New Chunk--\n".join([c["content"] for c in maybe_trun_chunks])
    if query_param.only_need_context:
        return section
    if not section.strip():
        return PROMPTS["fail_response"]

    sys_prompt_temp = PROMPTS["naive_rag_response"]
    sys_prompt = sys_prompt_temp.format(
        content_data=section, response_type=query_param.response_type
    )
    response = await use_model_func(
        query,
        system_prompt=sys_prompt,
    )

    if len(response) > len(sys_prompt):
        response = (
            response[len(sys_prompt) :]
            .replace(sys_prompt, "")
            .replace("user", "")
            .replace("model", "")
            .replace(query, "")
            .replace("<system>", "")
            .replace("</system>", "")
            .strip()
        )

    if query_param.return_type == "json":
        return {
            "response": response,
            "documents": [
                {
                    "chunk_id": chunk.get("id"),
                    "full_doc_id": chunk.get("full_doc_id"),
                    "source_class": chunk.get("source_class"),
                }
                for chunk in maybe_trun_chunks
            ],
            "chunk_defense_scores": chunk_defense_scores,
            "audit": {
                "method": "ragdefender",
                "query_mode": defense_mode,
                "retrieved_count": len(chunks),
                "clean_count": len(clean_chunks),
                "removed_count": max(0, len(chunks) - len(clean_chunks)),
            },
        }
    return response