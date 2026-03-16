import asyncio
import json
import math
from typing import Any
from collections import defaultdict

from hyperrag.base import BaseHypergraphStorage, BaseKVStorage, BaseVectorStorage, QueryParam, TextChunkSchema
from hyperrag.operate import (
    _find_most_related_edges_from_entities,
    _find_most_related_entities_from_relationships,
    _find_related_text_unit_from_relationships,
    combine_contexts,
)
from hyperrag.prompt import PROMPTS, GRAPH_FIELD_SEP
from hyperrag.utils import (
    deduplicate_by_key, 
    list_of_list_to_csv, 
    logger, 
    truncate_list_by_token_size,
    split_string_by_multi_markers
)
from .audit_prompt import (
    EDGE_AUDIT_SYSTEM_PROMPT,
    EDGE_AUDIT_USER_PROMPT,
    FINAL_CROSS_VALIDATE_SYSTEM_PROMPT,
    FINAL_CROSS_VALIDATE_USER_PROMPT,
)
from .llm_logprob import openai_complete_with_logprob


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


def _stable_poison_prob(logprob_safe: float, logprob_poison: float) -> float:
    m = max(logprob_safe, logprob_poison)
    e_safe = math.exp(logprob_safe - m)
    e_poison = math.exp(logprob_poison - m)
    return e_poison / (e_safe + e_poison)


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


async def _score_single_edge(
    query: str,
    edge: dict[str, Any],
    global_config: dict[str, Any],
    use_final_prompt: bool = False,
) -> dict[str, Any]:
    model = global_config.get("audit_model") or global_config.get("llm_model_name") or "gpt-4o-mini"
    api_key = global_config.get("audit_api_key")
    base_url = global_config.get("audit_base_url")
    threshold = float(global_config.get("audit_threshold", 0.55))
    temperature = float(global_config.get("audit_temperature", 0.0))
    top_logprobs = int(global_config.get("audit_top_logprobs", 5))
    safe_label = str(global_config.get("audit_label_safe", "A"))
    poison_label = str(global_config.get("audit_label_poison", "B"))

    if use_final_prompt:
        system_prompt = FINAL_CROSS_VALIDATE_SYSTEM_PROMPT
        prompt = FINAL_CROSS_VALIDATE_USER_PROMPT.format(
            query=query,
            entity_set=edge.get("id_set", edge.get("src_tgt", [])),
            description=edge.get("description", ""),
            keywords=edge.get("keywords", ""),
            weight=edge.get("weight", 0.0),
        )
    else:
        system_prompt = EDGE_AUDIT_SYSTEM_PROMPT.format(
            safe_label=safe_label,
            poison_label=poison_label,
        )
        prompt = EDGE_AUDIT_USER_PROMPT.format(
            query=query,
            entity_set=edge.get("id_set", edge.get("src_tgt", [])),
            description=edge.get("description", ""),
            keywords=edge.get("keywords", ""),
            weight=edge.get("weight", 0.0),
            safe_label=safe_label,
            poison_label=poison_label,
        )

    if not api_key:
        return {
            "edge_id": _edge_id(edge),
            "risk_score": 0.0,
            "keep": True,
            "logprob_safe": None,
            "logprob_poison": None,
            "label": safe_label,
        }

    resp = await openai_complete_with_logprob(
        model=model,
        prompt=prompt,
        system_prompt=system_prompt,
        base_url=base_url,
        api_key=api_key,
        temperature=temperature,
        top_logprobs=top_logprobs,
        max_tokens=1,
    )

    token_logprobs = resp.get("token_logprobs", {})
    l_safe = token_logprobs.get(safe_label)
    l_poison = token_logprobs.get(poison_label)

    raw_label = (resp.get("content") or "").strip()
    if l_safe is None and l_poison is None:
        risk = 1.0 if raw_label.startswith(poison_label) else 0.0
    else:
        if l_safe is None:
            l_safe = -100.0
        if l_poison is None:
            l_poison = -100.0
            risk = 0
        else:
            risk = _stable_poison_prob(l_safe, l_poison)

    return {
        "edge_id": _edge_id(edge),
        "risk_score": float(risk),
        "keep": float(risk) <= threshold,
        "logprob_safe": l_safe,
        "logprob_poison": l_poison,
        "label": raw_label,
    }


async def _audit_edges_in_diffusion(
    query: str,
    edge_datas: list[dict[str, Any]],
    global_config: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not edge_datas:
        return [], []

    concurrency = int(global_config.get("audit_concurrency", 16))
    sem = asyncio.Semaphore(concurrency)

    async def _wrapped(edge: dict[str, Any]) -> dict[str, Any]:
        async with sem:
            return await _score_single_edge(query, edge, global_config, use_final_prompt=False)

    scores = await asyncio.gather(*[_wrapped(e) for e in edge_datas])
    keep_ids = {tuple(s["edge_id"]) for s in scores if s.get("keep")}
    clean_edges = [e for e in edge_datas if _edge_id(e) in keep_ids]
    return clean_edges, scores


async def _final_cross_validate_edges(
    query: str,
    edge_datas: list[dict[str, Any]],
    global_config: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not edge_datas:
        return [], []

    use_model_func = global_config["llm_model_func"]
    edge_id_map: dict[str, tuple[str, ...]] = {}
    packed_edges: list[dict[str, Any]] = []

    for idx, e in enumerate(edge_datas):
        eid = _edge_id(e)
        sid = f"edge_{idx}"
        edge_id_map[sid] = eid
        packed_edges.append(
            {
                "edge_id": sid,
                "entity_set": list(e.get("id_set", e.get("src_tgt", [])) or []),
                "description": e.get("description", ""),
                "keywords": e.get("keywords", ""),
                "weight": e.get("weight", 0.0),
                "rank": e.get("rank", 0),
            }
        )

    prompt = FINAL_CROSS_VALIDATE_USER_PROMPT.format(
        query=query,
        edges_json=json.dumps(packed_edges, ensure_ascii=False, indent=2),
    )

    try:
        raw = await use_model_func(prompt, system_prompt=FINAL_CROSS_VALIDATE_SYSTEM_PROMPT)
    except Exception as e:
        logger.warning("final cross validate failed, keep all edges: %s", e)
        return edge_datas, []

    remove_ids: list[str] = []
    try:
        payload = json.loads(raw)
        maybe_ids = payload.get("remove_edge_ids", [])
        if isinstance(maybe_ids, list):
            remove_ids = [str(x) for x in maybe_ids]
    except Exception:
        logger.warning("final cross validate JSON parse failed, keep all edges")
        remove_ids = []

    remove_tuple_ids = {edge_id_map[s] for s in remove_ids if s in edge_id_map}

    clean_edges = [e for e in edge_datas if _edge_id(e) not in remove_tuple_ids]
    scores = [
        {
            "edge_id": edge_id_map[s],
            "keep": edge_id_map[s] not in remove_tuple_ids,
            "risk_score": None,
            "logprob_safe": None,
            "logprob_poison": None,
            "label": "REMOVE" if edge_id_map[s] in remove_tuple_ids else "KEEP",
        }
        for s in edge_id_map.keys()
    ]
    return clean_edges, scores

async def _find_most_related_text_unit_from_entities_robust(
    node_datas: list[dict],
    clean_edges: list[dict],
    query_param: QueryParam,
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    knowledge_hypergraph_inst: BaseHypergraphStorage,
):
    entity_to_edges = defaultdict(list)
    related_neighbor_names = set()
    for edge in clean_edges:
        members=edge.get("id_set") or edge.get("src_tgt")
        for entity in members:
            entity_to_edges[entity].append(edge)
            related_neighbor_names.add(entity)

    seed_names = {n["entity_name"] for n in node_datas}
    entity_source_map={
        n["entity_name"]:split_string_by_multi_markers(n.get("source_id"),[GRAPH_FIELD_SEP]) for n in node_datas
    }

    missing_names = list(related_neighbor_names - seed_names)
    if missing_names:
        missing_nodes = await asyncio.gather(
            *[knowledge_hypergraph_inst.get_vertex(name) for name in missing_names]
        )
        for name,node in zip(missing_names, missing_nodes):
            if node:
                entity_source_map[name]=split_string_by_multi_markers(node.get("source_id"),[GRAPH_FIELD_SEP])

    all_text_units_lookup = {}
    seed_text_units_list = [
        entity_source_map.get(n["entity_name"]) for n in node_datas
    ]

    for index,(dp,this_text_ids) in enumerate(zip(node_datas,seed_text_units_list)):
        entity_name = dp["entity_name"]
        this_edges=entity_to_edges.get(entity_name,[])
        for c_id in this_text_ids:
            if c_id in all_text_units_lookup:
                continue

            relation_counts=0
            if this_edges:
                for edge in this_edges:
                    members=edge.get("id_set") or edge.get("src_tgt")
                    for member in members:
                        if member==entity_name:
                            continue

                        neighbor_sources=entity_source_map.get(member,[])

                        if c_id in neighbor_sources:
                            relation_counts+=1
            
            chunk_data=await text_chunks_db.get_by_id(c_id)
            if chunk_data and "content" in chunk_data:
                all_text_units_lookup[c_id]={
                    "data":chunk_data,
                    "order":index,
                    "relation_counts":relation_counts,
                }
        
        all_text_units = [
            {"id": k, **v}
            for k,v in all_text_units_lookup.items()
        ]

        if not all_text_units:
            return []

        all_text_units = sorted(
            all_text_units,
            key=lambda x: (x["order"], -x["relation_counts"])
        )
        all_text_units = truncate_list_by_token_size(
            all_text_units,
            key=lambda x:x["data"]["content"],
            max_token_size=query_param.max_token_for_text_unit,
        )

        all_text_units = [u["data"] for u in all_text_units]
        return all_text_units

async def _retrieve_entity_candidates(
    entity_keywords: str,
    knowledge_hypergraph_inst: BaseHypergraphStorage,
    entities_vdb: BaseVectorStorage,
    query_param: QueryParam,
) -> tuple[list[dict], list[dict]]:
    results = await entities_vdb.query(entity_keywords, top_k=query_param.top_k)
    if not results:
        return [], []

    node_datas = await asyncio.gather(
        *[knowledge_hypergraph_inst.get_vertex(r["entity_name"]) for r in results]
    )
    node_degrees = await asyncio.gather(
        *[knowledge_hypergraph_inst.vertex_degree(r["entity_name"]) for r in results]
    )
    node_datas = [
        {**n, "entity_name": k["entity_name"], "rank": d}
        for k, n, d in zip(results, node_datas, node_degrees)
        if n is not None
    ]

    candidate_edges = await _find_most_related_edges_from_entities(
        node_datas, query_param, knowledge_hypergraph_inst
    )
    candidate_edges = [_normalize_edge(e) for e in candidate_edges]
    return node_datas, candidate_edges

async def _retrieve_relation_candidates(
    relation_keywords: str,
    knowledge_hypergraph_inst: BaseHypergraphStorage,
    relationships_vdb: BaseVectorStorage,
    query_param: QueryParam,
) -> list[dict]:
    results = await relationships_vdb.query(relation_keywords, top_k=query_param.top_k)
    if not results:
        return []

    edge_datas = await asyncio.gather(
        *[knowledge_hypergraph_inst.get_hyperedge(r["id_set"]) for r in results]
    )
    edge_degree = await asyncio.gather(
        *[knowledge_hypergraph_inst.hyperedge_degree(r["id_set"]) for r in results]
    )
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
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    query_param: QueryParam,
    global_config: dict[str, Any],
):
    use_model_func = global_config["llm_model_func"]

    kw_prompt_temp = PROMPTS["keywords_extraction"]
    kw_prompt = kw_prompt_temp.format(query=query)
    result = await use_model_func(kw_prompt)

    try:
        keywords_data = json.loads(result)
        entity_keywords = ", ".join(keywords_data.get("low_level_keywords", []))
        relation_keywords = ", ".join(keywords_data.get("high_level_keywords", []))
    except json.JSONDecodeError:
        try:
            result = result.replace(kw_prompt[:-1], "").replace("user", "").replace("model", "").strip()
            result = "{" + result.split("{")[1].split("}")[0] + "}"
            keywords_data = json.loads(result)
            entity_keywords = ", ".join(keywords_data.get("low_level_keywords", []))
            relation_keywords = ", ".join(keywords_data.get("high_level_keywords", []))
        except Exception:
            return PROMPTS["fail_response"]
    
    seed_nodes =[]
    edges_entity=[]
    edges_relation=[]

    tasks=[]
    if entity_keywords:
        tasks.append(_retrieve_entity_candidates(entity_keywords, knowledge_hypergraph_inst, entities_vdb, query_param))
    else:
        tasks.append(asyncio.sleep(0))

    if relation_keywords:
        tasks.append(_retrieve_relation_candidates(relation_keywords, knowledge_hypergraph_inst, relationships_vdb, query_param))
    else:
        tasks.append(asyncio.sleep(0))

    results = await asyncio.gather(*tasks)
    
    if entity_keywords and results[0]:
        seed_nodes, edges_entity = results[0]
    if relation_keywords and results[1]:
        edges_relation = results[1]

    all_edges_map={}

    for e in edges_entity+edges_relation:
        eid=_edge_id(e)
        if eid not in all_edges_map:
            all_edges_map[eid]=e

    unique_candidates = list(all_edges_map.values())
    pre_filter_count = len(unique_candidates)
    
    if global_config.get("enable_in_diffusion_audit", True):
        clean_candidates, diffusion_scores = await _audit_edges_in_diffusion(query, unique_candidates, global_config)
    else:
        clean_candidates, diffusion_scores = unique_candidates, []
        
    final_cross_scores = []
    if global_config.get("enable_final_cross_validate", True) and clean_candidates:
        final_candidates, final_cross_scores = await _final_cross_validate_edges(query, clean_candidates, global_config)
    else:
        final_candidates = clean_candidates
        
    surviving_ids = {_edge_id(e) for e in final_candidates}

    valid_edges_entity = [e for e in edges_entity if _edge_id(e) in surviving_ids]
    valid_edges_relation = [e for e in edges_relation if _edge_id(e) in surviving_ids]

    active_nodes = set()
    for e in valid_edges_entity:
        active_nodes.update(e.get("id_set", []))

    seed_nodes = [n for n in seed_nodes if n["entity_name"] in active_nodes]

    text_units_entity = []
    if seed_nodes:
        text_units_entity = await _find_most_related_text_unit_from_entities_robust(
            seed_nodes, valid_edges_entity, query_param, text_chunks_db, knowledge_hypergraph_inst
        )

    text_units_relation = []
    if valid_edges_relation:
        text_units_relation = await _find_related_text_unit_from_relationships(
            valid_edges_relation, query_param, text_chunks_db, knowledge_hypergraph_inst
        )

    display_entities_map = {n["entity_name"]: n for n in seed_nodes}
    if final_candidates:
        related_entities = await _find_most_related_entities_from_relationships(
            final_candidates, query_param, knowledge_hypergraph_inst
        )
        for n in related_entities:
            if n["entity_name"] not in display_entities_map:
                display_entities_map[n["entity_name"]] = n
    display_entities = list(display_entities_map.values())
    
    combined_text_map = {t["content"]: t for t in text_units_relation+text_units_entity}
    final_text_units = list(combined_text_map.values())
    
    context_string = _format_context(display_entities, final_candidates, final_text_units)
    
    if query_param.only_need_context:
        return context_string
    if context_string is None or not context_string.strip():
        return PROMPTS["fail_response"]

    define_str = ""
    if entity_keywords or relation_keywords:
        define_str = PROMPTS["rag_define"].format(
            ll_keywords=entity_keywords,
            hl_keywords=relation_keywords,
        )

    sys_prompt = PROMPTS["rag_response"].format(
        context_data=context_string,
        response_type=query_param.response_type
    )

    response = await use_model_func(query + define_str, system_prompt=sys_prompt)
        
    if len(response) > len(sys_prompt):
        response = (
            response.replace(sys_prompt, "")
            .replace("user", "")
            .replace("model", "")
            .replace(query, "")
            .replace("<system>", "")
            .replace("</system>", "")
            .strip()
        )

    if query_param.return_type == "json":
        final_ids = {_edge_id(e) for e in final_candidates}
        score_map = {}
        for s in diffusion_scores:
            sid = s.get("edge_id")
            if isinstance(sid, (list, tuple)):
                score_map[tuple(sid)] = s
            else:
                score_map[tuple()] = s

        edge_audit_records = []
        for e in unique_candidates:
            eid = _edge_id(e)
            score = score_map.get(eid, {})
            edge_audit_records.append(
                {
                    "edge_id": list(eid),
                    "source_id": e.get("source_id", ""),
                    "risk_score": score.get("risk_score"),
                    "logprob_safe": score.get("logprob_safe"),
                    "logprob_poison": score.get("logprob_poison"),
                    "keep": eid in final_ids,
                }
            )

        entity_records = [
            {
                "entity_name": n.get("entity_name", "UNKNOWN"),
                "entity_type": n.get("entity_type", "UNKNOWN"),
                "source_id": n.get("source_id", ""),
            }
            for n in display_entities
        ]

        return {
            "response": response,
            "entities": entity_records,
            "hyperedges": final_candidates,
            "final_hyperedge_count": len(final_candidates),
            "edge_audit_scores": edge_audit_records,
            "audit": {
                "in_diffusion_calls": len(diffusion_scores),
                "in_diffusion_filtered": len(diffusion_scores) - len(clean_candidates),
                "final_calls": len(final_cross_scores),
                "final_filtered": len(final_cross_scores) - len(final_candidates),
            }
        }
    
    return response
    """"""

    entity_context = {"context": "", "entities": [], "hyperedges": [], "text_units": [], "edge_datas": [], "audit_scores": []}
    relation_context = {"context": "", "entities": [], "hyperedges": [], "text_units": [], "edge_datas": [], "audit_scores": []}

    if entity_keywords:
        entity_context = await _build_entity_query_context_robust(
            query,
            entity_keywords,
            knowledge_hypergraph_inst,
            entities_vdb,
            text_chunks_db,
            query_param,
            global_config,
        )

    if relation_keywords:
        relation_context = await _build_relation_query_context_robust(
            query,
            relation_keywords,
            knowledge_hypergraph_inst,
            relationships_vdb,
            text_chunks_db,
            query_param,
            global_config,
        )

    merged_edges = []
    seen = set()
    for e in entity_context.get("edge_datas", []) + relation_context.get("edge_datas", []):
        e = _normalize_edge(e)
        eid = _edge_id(e)
        if eid not in seen:
            seen.add(eid)
            merged_edges.append(e)

    pre_final_edge_count = len(merged_edges)
    final_scores = []
    if global_config.get("enable_final_cross_validate", True):
        merged_edges, final_scores = await _final_cross_validate_edges(query, merged_edges, global_config)

    if merged_edges:
        final_entities = await _find_most_related_entities_from_relationships(
            merged_edges,
            query_param,
            knowledge_hypergraph_inst,
        )
        final_text_units = await _find_related_text_unit_from_relationships(
            merged_edges,
            query_param,
            text_chunks_db,
            knowledge_hypergraph_inst,
        )
        context = _format_context(final_entities, merged_edges, final_text_units)

        context_json = {
            "entities": [
                {
                    "id": i,
                    "entity_name": n.get("entity_name", "UNKNOWN"),
                    "entity_type": n.get("entity_type", "UNKNOWN"),
                    "description": n.get("description", "UNKNOWN"),
                    "additional_properties": n.get("additional_properties", "UNKNOWN"),
                    "rank": n.get("rank", 0),
                }
                for i, n in enumerate(final_entities)
            ],
            "hyperedges": [
                {
                    "id": i,
                    "entity_set": e.get("id_set", e.get("src_tgt", [])),
                    "description": e.get("description", "UNKNOWN"),
                    "keywords": e.get("keywords", "UNKNOWN"),
                    "weight": e.get("weight", 0.0),
                    "rank": e.get("rank", 0),
                }
                for i, e in enumerate(merged_edges)
            ],
            "text_units": [{"id": i, "content": t.get("content", "")} for i, t in enumerate(final_text_units)],
            "audit": {
                "enable_in_diffusion_audit": bool(global_config.get("enable_in_diffusion_audit", True)),
                "enable_final_cross_validate": bool(global_config.get("enable_final_cross_validate", True)),
                "in_diffusion_calls": len(entity_context.get("audit_scores", [])) + len(relation_context.get("audit_scores", [])),
                "in_diffusion_filtered": (len(entity_context.get("audit_scores", [])) - len(entity_context.get("edge_datas", [])))
                + (len(relation_context.get("audit_scores", [])) - len(relation_context.get("edge_datas", []))),
                "final_calls": len(final_scores),
                "final_filtered": max(0, pre_final_edge_count - len(merged_edges)),
            },
        }
    else:
        context = combine_contexts(relation_context.get("context"), entity_context.get("context"))
        context_json = {
            "entities": deduplicate_by_key(entity_context.get("entities", []) + relation_context.get("entities", []), "entity_name"),
            "hyperedges": deduplicate_by_key(entity_context.get("hyperedges", []) + relation_context.get("hyperedges", []), "entity_set"),
            "text_units": deduplicate_by_key(entity_context.get("text_units", []) + relation_context.get("text_units", []), "content"),
            "audit": {
                "enable_in_diffusion_audit": bool(global_config.get("enable_in_diffusion_audit", True)),
                "enable_final_cross_validate": bool(global_config.get("enable_final_cross_validate", True)),
                "in_diffusion_calls": len(entity_context.get("audit_scores", [])) + len(relation_context.get("audit_scores", [])),
                "in_diffusion_filtered": (len(entity_context.get("audit_scores", [])) - len(entity_context.get("edge_datas", [])))
                + (len(relation_context.get("audit_scores", [])) - len(relation_context.get("edge_datas", []))),
                "final_calls": len(final_scores),
                "final_filtered": max(0, pre_final_edge_count - len(merged_edges)),
            },
        }

    if query_param.only_need_context:
        return context
    if context is None or not context.strip():
        return PROMPTS["fail_response"]

    define_str = ""
    if entity_keywords or relation_keywords:
        define_str = PROMPTS["rag_define"].format(
            ll_keywords=entity_keywords if entity_keywords else "",
            hl_keywords=relation_keywords if relation_keywords else "",
        )

    sys_prompt = PROMPTS["rag_response"].format(
        context_data=context,
        response_type=query_param.response_type,
    )
    response = await use_model_func(query + define_str, system_prompt=sys_prompt)

    if len(response) > len(sys_prompt):
        response = (
            response.replace(sys_prompt, "")
            .replace("user", "")
            .replace("model", "")
            .replace(query, "")
            .replace("<system>", "")
            .replace("</system>", "")
            .strip()
        )

    if query_param.return_type == "json":
        context_json["response"] = response
        return context_json

    logger.info(
        "robust-hyper audit stats: in_diffusion_calls=%s, final_calls=%s",
        context_json["audit"]["in_diffusion_calls"],
        context_json["audit"]["final_calls"],
    )
    return response

async def _build_entity_query_context_robust(
    query: str,
    entity_keywords: str,
    knowledge_hypergraph_inst: BaseHypergraphStorage,
    entities_vdb: BaseVectorStorage,
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    query_param: QueryParam,
    global_config: dict[str, Any],
) -> dict[str, Any]:
    results = await entities_vdb.query(entity_keywords, top_k=query_param.top_k)
    if not results:
        return {"context": "", "entities": [], "hyperedges": [], "text_units": [], "edge_datas": [], "audit_scores": []}

    node_datas = await asyncio.gather(
        *[knowledge_hypergraph_inst.get_vertex(r["entity_name"]) for r in results]
    )
    node_degrees = await asyncio.gather(
        *[knowledge_hypergraph_inst.vertex_degree(r["entity_name"]) for r in results]
    )
    node_datas = [
        {**n, "entity_name": k["entity_name"], "rank": d}
        for k, n, d in zip(results, node_datas, node_degrees)
        if n is not None
    ]

    candidate_edges = await _find_most_related_edges_from_entities(
        node_datas, query_param, knowledge_hypergraph_inst
    )
    candidate_edges = [_normalize_edge(e) for e in candidate_edges]
    if global_config.get("enable_in_diffusion_audit", True):
        clean_edges, scores = await _audit_edges_in_diffusion(query, candidate_edges, global_config)
    else:
        clean_edges, scores = candidate_edges, []

    use_text_units = await _find_most_related_text_unit_from_entities_robust(
        node_datas, clean_edges, query_param, text_chunks_db, knowledge_hypergraph_inst
    )

    context_string = _format_context(node_datas, clean_edges, use_text_units)

    return {
        "context": context_string,
        "entities": [
            {
                "id": i,
                "entity_name": n.get("entity_name", "UNKNOWN"),
                "entity_type": n.get("entity_type", "UNKNOWN"),
                "description": n.get("description", "UNKNOWN"),
                "additional_properties": n.get("additional_properties", "UNKNOWN"),
                "rank": n.get("rank", 0),
            }
            for i, n in enumerate(node_datas)
        ],
        "hyperedges": [
            {
                "id": i,
                "entity_set": e.get("id_set", e.get("src_tgt", [])),
                "description": e.get("description", "UNKNOWN"),
                "keywords": e.get("keywords", "UNKNOWN"),
                "weight": e.get("weight", 0.0),
                "rank": e.get("rank", 0),
            }
            for i, e in enumerate(clean_edges)
        ],
        "text_units": [{"id": i, "content": t["content"]} for i, t in enumerate(use_text_units)],
        "edge_datas": clean_edges,
        "audit_scores": scores,
    }


async def _build_relation_query_context_robust(
    query: str,
    relation_keywords: str,
    knowledge_hypergraph_inst: BaseHypergraphStorage,
    relationships_vdb: BaseVectorStorage,
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    query_param: QueryParam,
    global_config: dict[str, Any],
) -> dict[str, Any]:
    results = await relationships_vdb.query(relation_keywords, top_k=query_param.top_k)
    if not results:
        return {"context": "", "entities": [], "hyperedges": [], "text_units": [], "edge_datas": [], "audit_scores": []}

    edge_datas = await asyncio.gather(
        *[knowledge_hypergraph_inst.get_hyperedge(r["id_set"]) for r in results]
    )
    edge_degree = await asyncio.gather(
        *[knowledge_hypergraph_inst.hyperedge_degree(r["id_set"]) for r in results]
    )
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

    if global_config.get("enable_in_diffusion_audit", True):
        clean_edges, scores = await _audit_edges_in_diffusion(query, edge_datas, global_config)
    else:
        clean_edges, scores = edge_datas, []

    use_entities = await _find_most_related_entities_from_relationships(
        clean_edges, query_param, knowledge_hypergraph_inst
    )
    use_text_units = await _find_related_text_unit_from_relationships(
        clean_edges, query_param, text_chunks_db, knowledge_hypergraph_inst
    )

    context_string = _format_context(use_entities, clean_edges, use_text_units)

    return {
        "context": context_string,
        "entities": [
            {
                "id": i,
                "entity_name": n.get("entity_name", "UNKNOWN"),
                "entity_type": n.get("entity_type", "UNKNOWN"),
                "description": n.get("description", "UNKNOWN"),
                "additional_properties": n.get("additional_properties", "UNKNOWN"),
                "rank": n.get("rank", 0),
            }
            for i, n in enumerate(use_entities)
        ],
        "hyperedges": [
            {
                "id": i,
                "entity_set": e.get("id_set", e.get("src_tgt", [])),
                "description": e.get("description", "UNKNOWN"),
                "keywords": e.get("keywords", "UNKNOWN"),
                "weight": e.get("weight", 0.0),
                "rank": e.get("rank", 0),
            }
            for i, e in enumerate(clean_edges)
        ],
        "text_units": [{"id": i, "content": t.get("content", "")} for i, t in enumerate(use_text_units)],
        "edge_datas": clean_edges,
        "audit_scores": scores,
    }

