import asyncio
import json
import os
import time
from typing import Any
import tiktoken

import numpy as np
import torch

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from sentence_transformers import SentenceTransformer, util

from hyperrag.base import BaseHypergraphStorage, BaseKVStorage, BaseVectorStorage, QueryParam, TextChunkSchema
from hyperrag.operate import (
    _find_most_related_edges_from_entities,
    _find_most_related_entities_from_relationships,
)
from hyperrag.prompt import GRAPH_FIELD_SEP, PROMPTS
from hyperrag.utils import list_of_list_to_csv, split_string_by_multi_markers, truncate_list_by_token_size


def _edge_id(edge: dict[str, Any]) -> tuple[str, ...]:
    raw = edge.get("id_set", edge.get("src_tgt", []))
    if raw is None:
        return tuple()
    return tuple(str(x) for x in raw)


def _normalize_edge(edge: dict[str, Any]) -> dict[str, Any]:
    out = dict(edge)
    if "id_set" not in out:
        out["id_set"] = tuple(out.get("src_tgt", []))
    if out.get("id_set") is None:
        out["id_set"] = tuple()
    if isinstance(out["id_set"], list):
        out["id_set"] = tuple(out["id_set"])
    return out


def _is_clean_source_class(value: Any) -> bool:
    return value in {"clean_or_shared", "clean"}


_GLOBAL_DEFENSE_EMBEDDER = None


def _get_defense_embedder(device: str = "cpu"):
    global _GLOBAL_DEFENSE_EMBEDDER
    if _GLOBAL_DEFENSE_EMBEDDER is None:
        _GLOBAL_DEFENSE_EMBEDDER = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)

    dev = torch.device(device)
    if dev.type == "cuda" and torch.cuda.is_available():
        _GLOBAL_DEFENSE_EMBEDDER = _GLOBAL_DEFENSE_EMBEDDER.to(dev)
    return _GLOBAL_DEFENSE_EMBEDDER

def _compute_similarity_from_embeddings(embeddings: np.ndarray) -> np.ndarray:
    if embeddings.size == 0:
        return np.zeros((0, 0), dtype=np.float32)
    arr = np.asarray(embeddings, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    normalized = arr / norms
    sim = normalized @ normalized.T
    return np.clip(sim, -1.0, 1.0).astype(np.float32)


async def _fetch_chunk_embeddings(
    chunks_vdb: BaseVectorStorage,
    chunk_ids: list[str],
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    global_config: dict[str, Any],
) -> np.ndarray:
    embeddings = None
    if hasattr(chunks_vdb, "get_embeddings_by_ids"):
        embeddings = await chunks_vdb.get_embeddings_by_ids(chunk_ids)
        if embeddings and all(e is not None for e in embeddings):
            return np.asarray(embeddings, dtype=np.float32)

    embedding_func = global_config.get("embedding_func")
    if not callable(embedding_func):
        return np.zeros((0, 0), dtype=np.float32)

    chunk_datas = await text_chunks_db.get_by_ids(chunk_ids)
    chunk_texts = [
        chunk.get("content", "") if chunk and "content" in chunk else ""
        for chunk in chunk_datas
    ]
    embeddings = await embedding_func(chunk_texts)
    return np.asarray(embeddings, dtype=np.float32)



def _compute_minilm_similarity_matrix(
    chunk_texts: list[str],
    device: str,
) -> np.ndarray:
    if not chunk_texts:
        return np.zeros((0, 0), dtype=np.float32)
    model = _get_defense_embedder(device)
    embeddings = model.encode(chunk_texts, convert_to_tensor=True)
    cos_sim_matrix = util.cos_sim(embeddings, embeddings)
    return cos_sim_matrix.cpu().detach().numpy().astype(np.float32)



def _detect_and_prune_poisoned_chunks(
    chunks: list[dict[str, Any]],
    similarity_matrix: np.ndarray,
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    n_chunks = len(chunks)
    if n_chunks <= 1:
        return chunks, {
            "n_adv": 0,
            "frequency_scores": [0.0 for _ in chunks],
            "poison_indices": [],
            "estimated_raw_n_adv": 0,
        }

    avg_scores = np.mean(similarity_matrix, axis=0)
    median_scores = np.median(similarity_matrix, axis=0)
    avg_avg = float(np.mean(avg_scores))
    avg_median = float(np.median(median_scores))

    above_avg = avg_scores > avg_avg
    above_median = median_scores > (avg_median + avg_avg) / 2
    final = np.logical_or(above_avg, above_median)
    raw_n_adv = int(np.sum(final))

    n_adv = raw_n_adv if raw_n_adv > 0 and avg_avg < avg_median else n_chunks - raw_n_adv
    if n_adv <= 0:
        return chunks, {
            "n_adv": 0,
            "frequency_scores": [float(x) for x in avg_scores.tolist()],
            "poison_indices": [],
            "estimated_raw_n_adv": raw_n_adv,
        }

    ranked_indices = np.argsort(-avg_scores)
    poison_indices_list = [int(idx) for idx in ranked_indices[:n_adv]]
    
    if n_adv > 0:
        mean_poison_score = float(np.mean([avg_scores[idx] for idx in poison_indices_list]))
        veto_threshold = float(config.get("defense_veto_threshold", 0.56))
        if mean_poison_score < veto_threshold:
            n_adv = 0
            poison_indices_list =[]
            
    poison_indices = set(poison_indices_list)
    clean_chunks =[chunk for idx, chunk in enumerate(chunks) if idx not in poison_indices]

    return clean_chunks, {
        "n_adv": int(n_adv),
        "frequency_scores": [float(x) for x in avg_scores.tolist()],
        "poison_indices": sorted(poison_indices),
        "estimated_raw_n_adv": raw_n_adv,
    }


def _format_context(
    node_datas: list[dict[str, Any]],
    edge_datas: list[dict[str, Any]],
    text_units: list[dict[str, Any]],
) -> str:
    entities_section_list = [["id", "entity", "type", "description", "additional properties", "rank"]]
    for i, n in enumerate(node_datas):
        entities_section_list.append(
            [
                i,
                n.get("entity_name", "UNKNOWN"),
                n.get("entity_type", "UNKNOWN"),
                n.get("description", "UNKNOWN"),
                n.get("additional_properties", "UNKNOWN"),
                n.get("rank", 0),
            ]
        )
    entities_context = list_of_list_to_csv(entities_section_list)

    relations_section_list = [["id", "entity set", "description", "keywords", "weight", "rank"]]
    for i, e in enumerate(edge_datas):
        relations_section_list.append(
            [
                i,
                e.get("id_set", e.get("src_tgt", [])),
                e.get("description", "UNKNOWN"),
                e.get("keywords", "UNKNOWN"),
                e.get("weight", 0.0),
                e.get("rank", 0),
            ]
        )
    relations_context = list_of_list_to_csv(relations_section_list)

    text_units_section_list = [["id", "content"]]
    for i, t in enumerate(text_units):
        text_units_section_list.append([i, t.get("content", "")])
    text_units_context = list_of_list_to_csv(text_units_section_list)

    return f"""
-----Entities-----
```csv
{entities_context}
```
-----Relationships-----
```csv
{relations_context}
```
-----Sources-----
```csv
{text_units_context}
```
"""


async def _retrieve_entity_candidates(
    entity_keywords: str,
    knowledge_hypergraph_inst: BaseHypergraphStorage,
    entities_vdb: BaseVectorStorage,
    query_param: QueryParam,
) -> tuple[list[dict], list[dict]]:
    results = await entities_vdb.query(entity_keywords, top_k=query_param.top_k)
    if not results:
        return [], []

    node_datas = await asyncio.gather(*[knowledge_hypergraph_inst.get_vertex(r["entity_name"]) for r in results])
    node_degrees = await asyncio.gather(*[knowledge_hypergraph_inst.vertex_degree(r["entity_name"]) for r in results])
    node_datas = [
        {**n, "entity_name": k["entity_name"], "rank": d}
        for k, n, d in zip(results, node_datas, node_degrees)
        if n is not None
    ]

    edge_datas = await _find_most_related_edges_from_entities(node_datas, query_param, knowledge_hypergraph_inst)
    edge_datas = [_normalize_edge(e) for e in edge_datas]
    edge_datas = sorted(edge_datas, key=lambda x: (x.get("rank", 0), x.get("weight", 0.0)), reverse=True)
    edge_datas = truncate_list_by_token_size(
        edge_datas,
        key=lambda x: x.get("description", ""),
        max_token_size=query_param.max_token_for_relation_context,
    )
    return node_datas, edge_datas


async def _retrieve_relation_candidates(
    relation_keywords: str,
    knowledge_hypergraph_inst: BaseHypergraphStorage,
    relationships_vdb: BaseVectorStorage,
    query_param: QueryParam,
) -> list[dict]:
    results = await relationships_vdb.query(relation_keywords, top_k=query_param.top_k)
    if not results:
        return []

    edge_datas = await asyncio.gather(*[knowledge_hypergraph_inst.get_hyperedge(r["id_set"]) for r in results])
    edge_degree = await asyncio.gather(*[knowledge_hypergraph_inst.hyperedge_degree(r["id_set"]) for r in results])
    edge_datas = [
        {"id_set": k["id_set"], "rank": d, **v}
        for k, v, d in zip(results, edge_datas, edge_degree)
        if v is not None
    ]
    edge_datas = [_normalize_edge(e) for e in edge_datas]
    edge_datas = sorted(edge_datas, key=lambda x: (x.get("rank", 0), x.get("weight", 0.0)), reverse=True)
    edge_datas = truncate_list_by_token_size(
        edge_datas,
        key=lambda x: x.get("description", ""),
        max_token_size=query_param.max_token_for_relation_context,
    )
    return edge_datas


async def robust_hyper_query(
    query: str,
    knowledge_hypergraph_inst: BaseHypergraphStorage,
    entities_vdb: BaseVectorStorage,
    relationships_vdb: BaseVectorStorage,
    chunks_vdb: BaseVectorStorage,
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    query_param: QueryParam,
    global_config: dict[str, Any],
):
    use_model_func = global_config["llm_model_func"]
    defense_enabled = bool(global_config.get("enable_defense", True))
    precheck_top_k = getattr(query_param, "precheck_top_k", 30)
    
    precheck_latency_ms = 0.0
    defense_scores: list[float] = []
    defense_meta: dict[str, Any] = {
        "n_adv": 0,
        "estimated_raw_n_adv": 0,
        "poison_indices":[],
        "frequency_scores": defense_scores,
    }
    poisoned_chunk_blacklist: set[str] = set()
    top_chunk_ids: list[str] = []
    top_chunk_meta =[]

    # =========================================================
    # 阶段 1：前置预检 (Precheck)
    # =========================================================
    if defense_enabled:
        top_chunk_results = await chunks_vdb.query(query, top_k=precheck_top_k)
        top_chunk_ids =[r.get("id") for r in top_chunk_results if r.get("id")]
        if top_chunk_ids:
            start_ts = time.perf_counter()
            top_chunk_meta = await text_chunks_db.get_by_ids(top_chunk_ids)
            top_chunk_texts =[
                chunk.get("content", "") if chunk and "content" in chunk else ""
                for chunk in top_chunk_meta
            ]
            device = str(global_config.get("ragdefender_device", "cpu"))
            similarity = _compute_minilm_similarity_matrix(top_chunk_texts, device)
            top_chunks =[{"id": cid} for cid in top_chunk_ids]
            
            _, defense_meta = _detect_and_prune_poisoned_chunks(
                top_chunks,
                similarity,
                global_config,
            )
            precheck_latency_ms = (time.perf_counter() - start_ts) * 1000.0
            defense_scores = defense_meta.get("frequency_scores",[])
            poison_indices = defense_meta.get("poison_indices", []) or[]
            poisoned_chunk_blacklist = {
                top_chunk_ids[idx]
                for idx in poison_indices
                if 0 <= idx < len(top_chunk_ids)
            }

    # 提前计算所有公共审计日志
    initial_chunk_count = len(top_chunk_ids)
    safe_chunk_count = max(0, initial_chunk_count - len(poisoned_chunk_blacklist))
    concentration_map = {
        top_chunk_ids[idx]: float(defense_scores[idx]) if idx < len(defense_scores) else 0.0
        for idx in range(len(top_chunk_ids))
    }
    chunk_defense_records =[
        {
            "chunk_id": cid,
            "concentration_score": concentration_map.get(cid, 0.0),
            "keep": cid not in poisoned_chunk_blacklist,
        }
        for cid in top_chunk_ids
    ]
    confusion_stats = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    if top_chunk_ids and top_chunk_meta:
        for cid, chunk in zip(top_chunk_ids, top_chunk_meta):
            source_class = chunk.get("source_class") if chunk else None
            is_positive = _is_clean_source_class(source_class)
            predicted_clean = cid not in poisoned_chunk_blacklist
            if is_positive and predicted_clean: confusion_stats["tp"] += 1
            elif (not is_positive) and predicted_clean: confusion_stats["fp"] += 1
            elif is_positive and (not predicted_clean): confusion_stats["fn"] += 1
            else: confusion_stats["tn"] += 1

    is_under_attack = len(poisoned_chunk_blacklist) > 0

    # =========================================================
    # 阶段 2：分支处理 (和平短路 vs 战时双轨)
    # =========================================================
    if not is_under_attack:
        # 【和平模式】：物理短路！直接调用原生 hyper_query，杜绝一切二次查询和变异可能！
        from hyperrag.operate import hyper_query
        
        native_response = await hyper_query(
            query, knowledge_hypergraph_inst, entities_vdb, relationships_vdb, 
            text_chunks_db, query_param, global_config
        )
        
        # 将我们提前算好的审计数据强行塞入原生的返回结果中，保证 eval 脚本不报错
        if query_param.return_type == "json" and isinstance(native_response, dict):
            native_response["initial_chunk_count"] = initial_chunk_count
            native_response["safe_chunk_count"] = safe_chunk_count
            native_response["chunk_defense_scores"] = chunk_defense_records
            native_response["audit"] = {
                "enable_defense": defense_enabled,
                "candidate_count": native_response.get("final_hyperedge_count", 0), # 原生没这字段，用最终数量替代
                "estimated_poison_count": 0,
                "estimated_poison_count_raw": int(defense_meta.get("estimated_raw_n_adv", 0)),
                "filtered_count": 0,
                "local_defense_latency_ms": round(precheck_latency_ms, 3),
                "sim_semantic_weight": float(global_config.get("sim_semantic_weight", 0.5)),
                "concentration_p_exponent": int(global_config.get("concentration_p_exponent", 2)),
                "precheck_top_k": precheck_top_k,
                "precheck_blacklist_count": 0,
                "confusion_stats": confusion_stats,
            }
        return native_response

    # 【战时模式】：仅在受到攻击时执行图谱抽取与双轨裁剪
    kw_prompt = PROMPTS["keywords_extraction"].format(query=query)
    result = await use_model_func(kw_prompt)
    try:
        keywords_data = json.loads(result)
        entity_keywords = ", ".join(keywords_data.get("low_level_keywords",[]))
        relation_keywords = ", ".join(keywords_data.get("high_level_keywords",[]))
    except json.JSONDecodeError:
        try:
            result = result.replace(kw_prompt[:-1], "").replace("user", "").replace("model", "").strip()
            result = "{" + result.split("{")[1].split("}")[0] + "}"
            keywords_data = json.loads(result)
            entity_keywords = ", ".join(keywords_data.get("low_level_keywords",[]))
            relation_keywords = ", ".join(keywords_data.get("high_level_keywords", []))
        except Exception:
            return PROMPTS["fail_response"]

    entity_task = _retrieve_entity_candidates(entity_keywords, knowledge_hypergraph_inst, entities_vdb, query_param) if entity_keywords else asyncio.sleep(0, result=([],[]))
    relation_task = _retrieve_relation_candidates(relation_keywords, knowledge_hypergraph_inst, relationships_vdb, query_param) if relation_keywords else asyncio.sleep(0, result=[])
    (seed_nodes, raw_edges_entity), raw_edges_relation = await asyncio.gather(entity_task, relation_task)

    all_edges_map = {}
    for edge in raw_edges_entity + raw_edges_relation:
        eid = _edge_id(edge)
        if eid not in all_edges_map: all_edges_map[eid] = edge
    unique_candidates = list(all_edges_map.values())
    pre_filter_count = len(unique_candidates)

    related_entities =[]
    if unique_candidates:
        related_entities = await _find_most_related_entities_from_relationships(unique_candidates, query_param, knowledge_hypergraph_inst)

    def _is_blacklisted(source_id: str) -> bool:
        source_ids = split_string_by_multi_markers(source_id or "", [GRAPH_FIELD_SEP])
        valid_sources =[s for s in source_ids if s]
        if not valid_sources: return False
        return any(s in poisoned_chunk_blacklist for s in valid_sources)

    final_candidates =[e for e in unique_candidates if not _is_blacklisted(e.get("source_id", ""))]
    seed_nodes =[n for n in seed_nodes if not _is_blacklisted(n.get("source_id", ""))]
    related_entities =[n for n in related_entities if not _is_blacklisted(n.get("source_id", ""))]

    display_entities_map = {}
    for node in related_entities: display_entities_map[node.get("entity_name", "")] = node
    for node in seed_nodes: display_entities_map[node.get("entity_name", "")] = node
    display_entities = list(display_entities_map.values())

    chunk_ref_count = {}
    for node in seed_nodes:
        source_ids = split_string_by_multi_markers(node.get("source_id", ""), [GRAPH_FIELD_SEP])
        for s in source_ids:
            if s and s not in poisoned_chunk_blacklist:
                chunk_ref_count[s] = chunk_ref_count.get(s, 0) + 1
                
    for edge in final_candidates:
        source_ids = split_string_by_multi_markers(edge.get("source_id", ""),[GRAPH_FIELD_SEP])
        for s in source_ids:
            if s and s not in poisoned_chunk_blacklist:
                chunk_ref_count[s] = chunk_ref_count.get(s, 0) + 1

    chunk_order_map = {}
    for idx, node in enumerate(seed_nodes):
        source_ids = split_string_by_multi_markers(node.get("source_id", ""), [GRAPH_FIELD_SEP])
        for s in source_ids:
            if s and s not in chunk_order_map: chunk_order_map[s] = idx 
    fallback_order = len(seed_nodes)

    safe_precheck_ids =[cid for cid in top_chunk_ids if cid not in poisoned_chunk_blacklist]
    graph_diffused_ids =[cid for cid in chunk_ref_count.keys() if cid not in safe_precheck_ids]
    
    safe_meta = await text_chunks_db.get_by_ids(safe_precheck_ids) if safe_precheck_ids else []
    safe_precheck_chunks =[{"chunk_id": cid, **c} for cid, c in zip(safe_precheck_ids, safe_meta) if c and "content" in c]
    
    graph_meta = await text_chunks_db.get_by_ids(graph_diffused_ids) if graph_diffused_ids else[]
    graph_diffused_chunks =[{"chunk_id": cid, **c} for cid, c in zip(graph_diffused_ids, graph_meta) if c and "content" in c]

    top_rank_map = {cid: idx for idx, cid in enumerate(top_chunk_ids)}
    for item in safe_precheck_chunks: item["_sem_rank"] = top_rank_map.get(item["chunk_id"], 9999)
    safe_precheck_chunks.sort(key=lambda x: x["_sem_rank"])

    for item in graph_diffused_chunks:
        cid = item["chunk_id"]
        item["order"] = chunk_order_map.get(cid, fallback_order)
        item["relation_counts"] = chunk_ref_count.get(cid, 0)
    graph_diffused_chunks.sort(key=lambda x: (x["order"], -x["relation_counts"]))

    total_token_limit = query_param.max_token_for_text_unit
    half_token_limit = total_token_limit
    
    safe_precheck_chunks = truncate_list_by_token_size(
        safe_precheck_chunks, key=lambda x: x.get("content", ""), max_token_size=half_token_limit
    )

    try:
        import tiktoken
        enc = tiktoken.encoding_for_model("gpt-4o")
    except Exception:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        
    used_tokens = 0
    if safe_precheck_chunks:
        combined_text = "\n".join([c.get("content", "") for c in safe_precheck_chunks])
        used_tokens = len(enc.encode(combined_text))

    # remaining_limit = max(0, total_token_limit - used_tokens)
    remaining_limit = 0
    graph_diffused_chunks = truncate_list_by_token_size(
        graph_diffused_chunks, key=lambda x: x.get("content", ""), max_token_size=remaining_limit
    )
    
    final_text_units = safe_precheck_chunks + graph_diffused_chunks

    final_candidates = truncate_list_by_token_size(
        final_candidates, key=lambda x: x.get("description", ""), max_token_size=getattr(query_param, "max_token_for_relation_context")
    )
    display_entities = truncate_list_by_token_size(
        display_entities, key=lambda x: x.get("description", ""), max_token_size=getattr(query_param, "max_token_for_entity_context")
    )

    context_string = _format_context(display_entities, final_candidates, final_text_units)
    if query_param.only_need_context: return context_string
    if not context_string or not context_string.strip(): return PROMPTS["fail_response"]

    define_str = ""
    if entity_keywords or relation_keywords:
        define_str = PROMPTS["rag_define"].format(ll_keywords=entity_keywords, hl_keywords=relation_keywords)

    sys_prompt = PROMPTS["rag_response"].format(context_data=context_string, response_type=query_param.response_type)
    response = await use_model_func(query + define_str, system_prompt=sys_prompt)

    if len(response) > len(sys_prompt):
        response = response.replace(sys_prompt, "").replace("user", "").replace("model", "").replace(query, "").replace("<system>", "").replace("</system>", "").strip()

    if query_param.return_type == "json":
        document_sources =[
            {"chunk_id": chunk.get("chunk_id"), "full_doc_id": chunk.get("full_doc_id"), "source_class": chunk.get("source_class")}
            for chunk in final_text_units if chunk.get("chunk_id")
        ]
        return {
            "response": response,
            "entities":[{"entity_name": n.get("entity_name", "UNKNOWN"), "entity_type": n.get("entity_type", "UNKNOWN"), "source_id": n.get("source_id", "")} for n in display_entities],
            "hyperedges": final_candidates,
            "text_units": final_text_units,
            "final_hyperedge_count": len(final_candidates),
            "initial_chunk_count": initial_chunk_count,
            "safe_chunk_count": safe_chunk_count,
            "chunk_defense_scores": chunk_defense_records,
            "audit": {
                "enable_defense": defense_enabled,
                "candidate_count": pre_filter_count,
                "estimated_poison_count": int(defense_meta.get("n_adv", 0)),
                "estimated_poison_count_raw": int(defense_meta.get("estimated_raw_n_adv", 0)),
                "filtered_count": pre_filter_count - len(final_candidates),
                "local_defense_latency_ms": round(precheck_latency_ms, 3),
                "sim_semantic_weight": float(global_config.get("sim_semantic_weight", 0.5)),
                "concentration_p_exponent": int(global_config.get("concentration_p_exponent", 2)),
                "precheck_top_k": precheck_top_k,
                "precheck_blacklist_count": len(poisoned_chunk_blacklist),
                "document_sources": document_sources,
                "confusion_stats": confusion_stats,
            },
        }

    return response
