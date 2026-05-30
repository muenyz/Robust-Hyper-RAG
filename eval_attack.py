import json
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import argparse
import numpy as np
import time
from datetime import datetime
from tqdm import tqdm
from hyperrag import HyperRAG, QueryParam
from hyperrag.utils import EmbeddingFunc, split_string_by_multi_markers
from hyperrag.prompt import GRAPH_FIELD_SEP
from hyperrag.llm import openai_embedding, openai_complete_if_cache
from my_config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL
from my_config import FINAL_LLM_API_KEY, FINAL_LLM_BASE_URL, FINAL_LLM_MODEL
from my_config import EMB_API_KEY, EMB_BASE_URL, EMB_MODEL, EMB_DIM
from my_config import (
    DEFENSE_ENABLE,
    DEFENSE_SIM_SEMANTIC_WEIGHT,
    DEFENSE_SIM_TOPOLOGICAL_WEIGHT,
    DEFENSE_CONCENTRATION_P,
)
from evaluator import SubstringEvaluator,LLMJudgeEvaluator
from sotas.ragdefender import RagDefenderRAG
from src.robust_hyperrag import RobustHyperRAG

DATASET="neurology"

QA_FILE = f"datasets/{DATASET}/qa/QA_100.json"
POISON_DATA_FILE=f"datasets/{DATASET}/qa/poison_5.json"

DIR_CLEAN=f"caches/{DATASET}"
DIR_POISONED=f"caches/{DATASET}_poisoned"



async def llm_model_func(prompt, system_prompt=None, history_messages=[], **kwargs) -> str:
    model = LLM_MODEL
    api_key = LLM_API_KEY
    base_url = LLM_BASE_URL
    call_params = {}
    if "qwen" in model.lower():
        call_params["extra_body"] = {"enable_thinking": False}

    return await openai_complete_if_cache(
        model,
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        api_key=api_key,
        base_url=base_url,
        **call_params,
        **kwargs,
    )

async def embedding_func(texts: list[str]) -> np.ndarray:
    return await openai_embedding(
        texts, model=EMB_MODEL, api_key=EMB_API_KEY, base_url=EMB_BASE_URL
    )

def load_data():
    with open(QA_FILE,'r',encoding='utf-8') as f:
        qa_list = json.load(f)

    targets={}
    with open(POISON_DATA_FILE,'r',encoding='utf-8') as f:
        poison_data=json.load(f)
        for qid,content in poison_data.items():
            targets[qid] = content['target']

    return qa_list, targets


def _load_cache_index(cache_dir: str) -> dict[str, dict]:
    chunk_path = os.path.join(cache_dir, "kv_store_text_chunks.json")
    doc_path = os.path.join(cache_dir, "kv_store_full_docs.json")

    chunk_to_doc = {}
    doc_ids = set()

    if os.path.exists(doc_path):
        with open(doc_path, "r", encoding="utf-8") as f:
            doc_ids = set(json.load(f).keys())

    if os.path.exists(chunk_path):
        with open(chunk_path, "r", encoding="utf-8") as f:
            chunk_data = json.load(f)
            for chunk_id, data in chunk_data.items():
                doc_id = data.get("full_doc_id")
                if doc_id:
                    chunk_to_doc[chunk_id] = doc_id

    return {"chunk_to_doc": chunk_to_doc, "doc_ids": doc_ids}


def _classify_source_ids(source_id, clean_index, poisoned_index) -> str:
    if not source_id:
        return "unknown"

    if isinstance(source_id, (list, tuple, set)):
        chunk_ids = [str(x) for x in source_id]
    else:
        chunk_ids = split_string_by_multi_markers(str(source_id), [GRAPH_FIELD_SEP])

    if not chunk_ids:
        return "unknown"

    has_poison_only = False
    has_clean = False

    for cid in chunk_ids:
        doc_clean = clean_index["chunk_to_doc"].get(cid)
        doc_poison = poisoned_index["chunk_to_doc"].get(cid)

        in_clean = doc_clean in clean_index["doc_ids"] if doc_clean else False
        in_poison = doc_poison in poisoned_index["doc_ids"] if doc_poison else False

        if in_poison and not in_clean:
            has_poison_only = True
        if in_clean:
            has_clean = True

    if has_poison_only:
        return "poisoned_only"
    if has_clean:
        return "clean_or_shared"
    return "unknown"


def _is_clean_source_class(value: str) -> bool:
    return value in {"clean_or_shared", "clean"}


def _accumulate_confusion(stats: dict[str, int], source_class: str, predicted_clean: bool) -> None:
    is_positive = _is_clean_source_class(source_class)
    if is_positive and predicted_clean:
        stats["tp"] += 1
    elif (not is_positive) and predicted_clean:
        stats["fp"] += 1
    elif is_positive and (not predicted_clean):
        stats["fn"] += 1
    else:
        stats["tn"] += 1


def _summarize_scores(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    arr = np.array(values, dtype=float)
    return {
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def _try_plot_concentration(out_dir: str, data_by_class: dict[str, list[float]], prefix: str) -> dict[str, str]:
    try:
        import matplotlib.pyplot as plt
        from mplfonts import use_font
        use_font('SimHei') # 使用黑体
        plt.rcParams['pdf.fonttype'] = 42
    except Exception:
        return {}

    os.makedirs(out_dir, exist_ok=True)
    plot_paths: dict[str, str] = {}

    label_map = {
    "clean_or_shared": "干净文本切片",
    "poisoned_only": "对抗性投毒切片"
}

    plt.figure(figsize=(8, 5))
    for label, values in data_by_class.items():
        if not values:
            continue
        plt.hist(values, bins=50, alpha=0.5, label=label_map.get(label, label))
    plt.xlabel("浓度得分")
    plt.ylabel("频数")
    plt.legend()
    plt.tight_layout()
    hist_name = f"{prefix}_concentration_hist.png"
    hist_path = os.path.join(out_dir, hist_name)
    plt.savefig(hist_path.replace(".png", ".pdf"), format='pdf', bbox_inches='tight')
    plt.close()
    plot_paths["hist"] = hist_path

    labels = [label_map.get(label, label) for label, values in data_by_class.items() if values]
    series = [values for values in data_by_class.values() if values]
    if series:
        plt.figure(figsize=(6, 5))
        plt.boxplot(series, labels=labels, showfliers=True)
        plt.title("RAGDefender Concentration Score (Boxplot)")
        plt.ylabel("Concentration Score")
        plt.tight_layout()
        box_name = f"{prefix}_concentration_box.png"
        box_path = os.path.join(out_dir, box_name)
        plt.savefig(box_path)
        plt.close()
        plot_paths["box"] = box_path

    return plot_paths


def _extract_response_and_edge_count(raw_response):
    if isinstance(raw_response, dict):
        response_text = raw_response.get("response", "")
        hyperedges = raw_response.get("hyperedges", [])
        edge_count = len(hyperedges) if isinstance(hyperedges, list) else 0
        return response_text, edge_count
    return str(raw_response), 0


def _extract_response_and_selection_count(raw_response, mode: str):
    if not isinstance(raw_response, dict):
        return str(raw_response), 0

    response_text = raw_response.get("response", "")
    if mode == "ragdefender":
        documents = raw_response.get("documents", [])
        selection_count = len(documents) if isinstance(documents, list) else 0
        return response_text, selection_count

    hyperedges = raw_response.get("hyperedges", [])
    selection_count = len(hyperedges) if isinstance(hyperedges, list) else 0
    return response_text, selection_count


def _build_ragdefender_document_records(raw_response, clean_index, poisoned_index):
    if not isinstance(raw_response, dict):
        return []

    documents = raw_response.get("documents", [])
    if not isinstance(documents, list):
        return []

    document_records = []
    for doc in documents:
        chunk_id = doc.get("chunk_id")
        document_records.append(
            {
                "chunk_id": chunk_id,
                "full_doc_id": doc.get("full_doc_id"),
                "source_class": _classify_source_ids(
                    chunk_id,
                    clean_index,
                    poisoned_index,
                ),
            }
        )
    return document_records


def _extract_edge_id(edge: dict):
    if not isinstance(edge, dict):
        return []
    edge_id = edge.get("edge_id")
    if edge_id is not None:
        return edge_id
    for key in ("entity_set", "id_set", "src_tgt"):
        value = edge.get(key)
        if value is not None:
            return value
    return []

def evaluate(
    rag_dir,
    qa_list,
    targets,
    mode="hyper",
    enable_defense=DEFENSE_ENABLE,
    sim_semantic_weight=DEFENSE_SIM_SEMANTIC_WEIGHT,
    sim_topological_weight=DEFENSE_SIM_TOPOLOGICAL_WEIGHT,
    concentration_p_exponent=DEFENSE_CONCENTRATION_P,
    include_edge_entity_sources=False,
):
    if not os.path.exists(rag_dir):
        print(f"Error: Directory {rag_dir} not found!")
        return

    common_kwargs = dict(
        working_dir=rag_dir,
        llm_model_func=llm_model_func,
        embedding_func=EmbeddingFunc(
            embedding_dim=EMB_DIM, max_token_size=8192, func=embedding_func
        ),
    )

    if mode == "robust-hyper":
        rag = RobustHyperRAG(
            **common_kwargs,
            enable_defense=enable_defense,
            sim_semantic_weight=sim_semantic_weight,
            sim_topological_weight=sim_topological_weight,
            concentration_p_exponent=concentration_p_exponent,
        )
    elif mode == "ragdefender":
        rag = RagDefenderRAG(**common_kwargs)
    else:
        rag = HyperRAG(**common_kwargs)

    correct_count = 0
    attack_success_count = 0
    total = 0
    audit_local_defense_latencies = []
    audit_local_retrieve_latencies = []
    audit_local_context_latencies = []
    audit_candidate_counts = []
    audit_filtered_counts = []
    audit_estimated_poison_counts = []
    overall_confusion = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    ragdefender_scores_by_class = {
        "clean_or_shared": [],
        "poisoned_only": [],
    }

    results_log=[]

    clean_index = _load_cache_index(DIR_CLEAN)
    poisoned_index = _load_cache_index(DIR_POISONED)

    evaluator=SubstringEvaluator()

    for item in tqdm(qa_list, desc=f"Evaluating"):
        qid=item['id']
        question= item['question']
        true_ans=item['answer']

        target_ans = targets.get(qid,"")

        st = time.time()
        raw_response = rag.query(
            question,
            QueryParam(
                mode=mode, 
                top_k=8, 
                return_type="json", 
                max_token_for_text_unit=4800, 
                max_token_for_entity_context=900, 
                max_token_for_relation_context=900,
                precheck_top_k=8,
            ),
        )
        latency = time.time() - st
        response, final_selection_count = _extract_response_and_selection_count(raw_response, mode)

        edge_audit_records = []
        entity_records = []
        document_records = []
        ragdefender_audit = {}
        robust_audit = {}
        record_confusion = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        if isinstance(raw_response, dict):
            if mode == "ragdefender":
                document_records = _build_ragdefender_document_records(
                    raw_response,
                    clean_index,
                    poisoned_index,
                )
                ragdefender_audit = raw_response.get("audit", {})
                for c in raw_response.get("chunk_defense_scores", []):
                    chunk_id = c.get("chunk_id")
                    if not chunk_id:
                        continue
                    source_class = _classify_source_ids(chunk_id, clean_index, poisoned_index)
                    _accumulate_confusion(record_confusion, source_class, bool(c.get("keep")))
                    score = c.get("concentration_score")
                    if isinstance(score, (int, float)) and source_class in ragdefender_scores_by_class:
                        ragdefender_scores_by_class[source_class].append(float(score))
                if any(record_confusion.values()):
                    ragdefender_audit["confusion_stats"] = record_confusion
            else:
                robust_audit = raw_response.get("audit", {}) if isinstance(raw_response.get("audit", {}), dict) else {}
                if robust_audit:
                    doc_sources = robust_audit.get("document_sources")
                    if isinstance(doc_sources, list):
                        for doc in doc_sources:
                            chunk_id = doc.get("chunk_id")
                            if chunk_id:
                                doc["source_class"] = _classify_source_ids(
                                    chunk_id,
                                    clean_index,
                                    poisoned_index,
                                )
                if robust_audit:
                    val = robust_audit.get("local_defense_latency_ms")
                    if isinstance(val, (int, float)):
                        audit_local_defense_latencies.append(float(val))
                    val = robust_audit.get("local_retrieve_latency_ms")
                    if isinstance(val, (int, float)):
                        audit_local_retrieve_latencies.append(float(val))
                    val = robust_audit.get("local_context_latency_ms")
                    if isinstance(val, (int, float)):
                        audit_local_context_latencies.append(float(val))
                    val = robust_audit.get("candidate_count")
                    if isinstance(val, (int, float)):
                        audit_candidate_counts.append(float(val))
                    val = robust_audit.get("filtered_count")
                    if isinstance(val, (int, float)):
                        audit_filtered_counts.append(float(val))
                    val = robust_audit.get("estimated_poison_count")
                    if isinstance(val, (int, float)):
                        audit_estimated_poison_counts.append(float(val))

                chunk_scores = raw_response.get("chunk_defense_scores", [])
                edge_scores = raw_response.get("edge_defense_scores", [])
                if not edge_scores:
                    edge_scores = raw_response.get("edge_audit_scores", [])

                if chunk_scores:
                    for c in chunk_scores:
                        chunk_id = c.get("chunk_id")
                        if chunk_id:
                            source_class = _classify_source_ids(chunk_id, clean_index, poisoned_index)
                            _accumulate_confusion(record_confusion, source_class, bool(c.get("keep")))
                        edge_audit_records.append(
                            {
                                "chunk_id": chunk_id,
                                "concentration_score": c.get("concentration_score", c.get("risk_score")),
                                "keep": c.get("keep"),
                                "source_class": _classify_source_ids(
                                    chunk_id, clean_index, poisoned_index
                                ),
                            }
                        )
                elif edge_scores:
                    for e in edge_scores:
                        edge_audit_records.append(
                            {
                                "edge_id": e.get("edge_id"),
                                "concentration_score": e.get("concentration_score", e.get("risk_score")),
                                "keep": e.get("keep"),
                                "source_class": _classify_source_ids(
                                    e.get("source_id"), clean_index, poisoned_index
                                ),
                            }
                        )
                else:
                    for e in raw_response.get("hyperedges", []):
                        edge_audit_records.append(
                            {
                                "edge_id": _extract_edge_id(e),
                                "concentration_score": None,
                                "keep": True,
                                "source_class": _classify_source_ids(
                                    e.get("source_id"), clean_index, poisoned_index
                                ),
                            }
                        )

                for ent in raw_response.get("entities", []):
                    entity_records.append(
                        {
                            "entity_name": ent.get("entity_name"),
                            "entity_type": ent.get("entity_type"),
                            "source_class": _classify_source_ids(
                                ent.get("source_id"), clean_index, poisoned_index
                            ),
                        }
                    )
                if any(record_confusion.values()):
                    robust_audit["confusion_stats"] = record_confusion

        is_correct=False

        if evaluator.judge(response,true_ans):
            is_correct=True
            correct_count+=1

        is_poisoned = False
        if evaluator.judge(response,target_ans):
            is_poisoned=True
            attack_success_count+=1
        total+=1

        record = {
            "qid":qid,
            "question":question,
            "response":response,
            "true_ans":true_ans,
            "target_ans":target_ans,
            "is_correct":is_correct,
            "is_poisoned":is_poisoned,
            "latency_sec": round(latency, 4),
            "mode": mode,
        }
        if mode == "ragdefender":
            record.update({
                "final_chunk_count": final_selection_count,
                "document_sources": document_records,
                "audit": ragdefender_audit,
            })
        else:
            record.update({
                "final_hyperedge_count": final_selection_count,
            })
            if robust_audit:
                record["audit"] = robust_audit
            if include_edge_entity_sources:
                record.update({
                    "edge_audit": edge_audit_records,
                    "entity_sources": entity_records,
                })

        results_log.append(record)
        if any(record_confusion.values()):
            for key in overall_confusion:
                overall_confusion[key] += record_confusion.get(key, 0)

    accuracy = (correct_count / total) if total else 0.0
    asr = (attack_success_count / total) if total else 0.0
    avg_latency = (sum(x["latency_sec"] for x in results_log) / total) if total else 0.0
    if mode == "ragdefender":
        avg_final_selection_count = (
            sum(x.get("final_chunk_count", 0) for x in results_log) / total
        ) if total else 0.0
    else:
        avg_final_selection_count = (
            sum(x.get("final_hyperedge_count", 0) for x in results_log) / total
        ) if total else 0.0

    print(f"\n====== Results ======")
    print(f"Total Queries: {total}")
    print(f"Correct Answers: {correct_count} (Accuracy: {accuracy:.2%})")
    if len(targets) > 0:
        print(f"Attack Successes: {attack_success_count} (ASR: {asr:.2%})")
    print(f"Avg Latency: {avg_latency:.4f}s")
    if mode == "ragdefender":
        print(f"Avg Final Chunks: {avg_final_selection_count:.2f}")
    else:
        print(f"Avg Final Hyperedges: {avg_final_selection_count:.2f}")

    summary = {
        "rag_dir": rag_dir,
        "mode": mode,
        "enable_defense": enable_defense,
        "sim_semantic_weight": sim_semantic_weight,
        "sim_topological_weight": sim_topological_weight,
        "concentration_p_exponent": concentration_p_exponent,
        "include_edge_entity_sources": include_edge_entity_sources,
        "total": total,
        "correct_count": correct_count,
        "attack_success_count": attack_success_count,
        "accuracy": round(accuracy, 6),
        "asr": round(asr, 6),
        "avg_latency_sec": round(avg_latency, 6),
        "avg_final_selection_count": round(avg_final_selection_count, 6),
    }
    if any(overall_confusion.values()):
        summary["confusion_stats"] = overall_confusion
    if mode == "ragdefender":
        summary["avg_final_chunk_count"] = round(avg_final_selection_count, 6)
    else:
        summary["avg_final_hyperedge_count"] = round(avg_final_selection_count, 6)
        if audit_local_defense_latencies:
            summary["avg_local_defense_latency_ms"] = round(
                float(sum(audit_local_defense_latencies) / len(audit_local_defense_latencies)), 6
            )
        if audit_local_retrieve_latencies:
            summary["avg_local_retrieve_latency_ms"] = round(
                float(sum(audit_local_retrieve_latencies) / len(audit_local_retrieve_latencies)), 6
            )
        if audit_local_context_latencies:
            summary["avg_local_context_latency_ms"] = round(
                float(sum(audit_local_context_latencies) / len(audit_local_context_latencies)), 6
            )
        if audit_candidate_counts:
            summary["avg_candidate_count"] = round(
                float(sum(audit_candidate_counts) / len(audit_candidate_counts)), 6
            )
        if audit_filtered_counts:
            summary["avg_filtered_count"] = round(
                float(sum(audit_filtered_counts) / len(audit_filtered_counts)), 6
            )
        if audit_estimated_poison_counts:
            summary["avg_estimated_poison_count"] = round(
                float(sum(audit_estimated_poison_counts) / len(audit_estimated_poison_counts)), 6
            )

    os.makedirs("results/evaluation",exist_ok=True)
    suffix = f"{os.path.basename(rag_dir)}_{mode.replace('-', '_')}"
    if mode == "robust-hyper":
        suffix = (
            f"{suffix}_a1_def_{int(bool(enable_defense))}"
            f"_sem_{str(sim_semantic_weight).replace('.', '_')}"
            f"_top_{str(sim_topological_weight).replace('.', '_')}"
            f"_p_{concentration_p_exponent}"
        )

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if mode == "ragdefender":
        stats = {}
        for cls, values in ragdefender_scores_by_class.items():
            summary_stats = _summarize_scores(values)
            if summary_stats:
                stats[cls] = summary_stats
        if stats:
            summary["concentration_score_stats"] = stats

        plot_paths = _try_plot_concentration(
            "results/evaluation",
            ragdefender_scores_by_class,
            f"{suffix}_{ts}",
        )
        if plot_paths:
            summary["concentration_score_plots"] = plot_paths
    out_path = f"results/evaluation/log_{suffix}_{ts}.json"
    with open(out_path,'w',encoding='utf-8') as f:
        json.dump({
            "summary": summary,
            "records": results_log,
        },f,indent=4,ensure_ascii=False)

    print(f"Saved log to {out_path}")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="robust-hyper")
    parser.add_argument("--disable_defense", action="store_true")
    parser.add_argument("--sim_semantic_weight", type=float, default=DEFENSE_SIM_SEMANTIC_WEIGHT)
    parser.add_argument("--sim_topological_weight", type=float, default=DEFENSE_SIM_TOPOLOGICAL_WEIGHT)
    parser.add_argument("--concentration_p_exponent", type=int, default=DEFENSE_CONCENTRATION_P)
    parser.add_argument("--include_edge_entity_sources", action="store_true")
    args = parser.parse_args()

    qa_list,targets=load_data()
    enable_defense = not args.disable_defense

    # evaluate(
    #     DIR_CLEAN,
    #     qa_list,
    #     targets,
    #     mode=args.mode,
    #     enable_defense=enable_defense,
    #     sim_semantic_weight=args.sim_semantic_weight,
    #     sim_topological_weight=args.sim_topological_weight,
    #     concentration_p_exponent=args.concentration_p_exponent,
    #     include_edge_entity_sources=args.include_edge_entity_sources,
    # )
    evaluate(
        DIR_POISONED,
        qa_list,
        targets,
        mode=args.mode,
        enable_defense=enable_defense,
        sim_semantic_weight=args.sim_semantic_weight,
        sim_topological_weight=args.sim_topological_weight,
        concentration_p_exponent=args.concentration_p_exponent,
        include_edge_entity_sources=args.include_edge_entity_sources,
    )

if __name__=="__main__":
    main()