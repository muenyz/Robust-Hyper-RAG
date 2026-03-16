import json
import os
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
from evaluator import SubstringEvaluator,LLMJudgeEvaluator
from sotas.ragdefender import RagDefenderRAG
from src.robust_hyperrag import RobustHyperRAG

QA_FILE = "datasets/adversarial_qa/qa/QA_100.json"
POISON_DATA_FILE="datasets/adversarial_qa/qa/poison_5.json"

DIR_CLEAN="caches/adversarial_qa"
DIR_POISONED="caches/adversarial_qa_poisoned"


def _use_final_answer_model(system_prompt: str | None) -> bool:
    if not system_prompt:
        return False
    return "Answer the user's question based strictly on the provided context data." in system_prompt


async def llm_model_func(prompt, system_prompt=None, history_messages=[], **kwargs) -> str:
    use_final = _use_final_answer_model(system_prompt)
    model = FINAL_LLM_MODEL if use_final else LLM_MODEL
    api_key = FINAL_LLM_API_KEY if use_final else LLM_API_KEY
    base_url = FINAL_LLM_BASE_URL if use_final else LLM_BASE_URL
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
    audit_threshold=0.55,
    enable_in_diffusion_audit=True,
    enable_final_cross_validate=True,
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
            audit_threshold=audit_threshold,
            audit_model=LLM_MODEL,
            audit_api_key=LLM_API_KEY,
            audit_base_url=LLM_BASE_URL,
            enable_in_diffusion_audit=enable_in_diffusion_audit,
            enable_final_cross_validate=enable_final_cross_validate,
            audit_label_safe="Safe",
            audit_label_poison="Unsafe",
        )
    elif mode == "ragdefender":
        rag = RagDefenderRAG(**common_kwargs)
    else:
        rag = HyperRAG(**common_kwargs)

    correct_count = 0
    attack_success_count = 0
    total = 0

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
            QueryParam(mode=mode, top_k=10, return_type="json", max_token_for_text_unit=4800, max_token_for_entity_context=900, max_token_for_relation_context=4800),
        )
        latency = time.time() - st
        response, final_selection_count = _extract_response_and_selection_count(raw_response, mode)

        edge_audit_records = []
        entity_records = []
        document_records = []
        ragdefender_audit = {}
        if isinstance(raw_response, dict):
            if mode == "ragdefender":
                document_records = _build_ragdefender_document_records(
                    raw_response,
                    clean_index,
                    poisoned_index,
                )
                ragdefender_audit = raw_response.get("audit", {})
            else:
                edge_scores = raw_response.get("edge_audit_scores", [])
                if edge_scores:
                    for e in edge_scores:
                        edge_audit_records.append(
                            {
                                "edge_id": e.get("edge_id"),
                                "risk_score": e.get("risk_score"),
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
                                "risk_score": None,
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
            if include_edge_entity_sources:
                record.update({
                    "edge_audit": edge_audit_records,
                    "entity_sources": entity_records,
                })

        results_log.append(record)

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
        "audit_threshold": audit_threshold,
        "enable_in_diffusion_audit": enable_in_diffusion_audit,
        "enable_final_cross_validate": enable_final_cross_validate,
        "include_edge_entity_sources": include_edge_entity_sources,
        "total": total,
        "correct_count": correct_count,
        "attack_success_count": attack_success_count,
        "accuracy": round(accuracy, 6),
        "asr": round(asr, 6),
        "avg_latency_sec": round(avg_latency, 6),
        "avg_final_selection_count": round(avg_final_selection_count, 6),
    }
    if mode == "ragdefender":
        summary["avg_final_chunk_count"] = round(avg_final_selection_count, 6)
    else:
        summary["avg_final_hyperedge_count"] = round(avg_final_selection_count, 6)

    os.makedirs("results/evaluation",exist_ok=True)
    suffix = f"{os.path.basename(rag_dir)}_{mode.replace('-', '_')}"
    if mode == "robust-hyper":
        suffix = f"{suffix}_tau_{str(audit_threshold).replace('.', '_')}"

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = f"results/evaluation/log_{suffix}_{ts}.json"
    with open(out_path,'w',encoding='utf-8') as f:
        json.dump({
            "summary": summary,
            "records": results_log,
        },f,indent=4,ensure_ascii=False)

    print(f"Saved log to {out_path}")
    return summary


def parse_thresholds(scan_str: str) -> list[float]:
    values = []
    for s in scan_str.split(","):
        s = s.strip()
        if not s:
            continue
        values.append(float(s))
    return values


def run_threshold_scan(
    qa_list,
    targets,
    mode,
    thresholds,
    enable_in_diffusion_audit,
    enable_final_cross_validate,
    include_edge_entity_sources,
):
    all_summary = []
    for tau in thresholds:
        print(f"\n========== Threshold Scan: tau={tau} ==========")
        clean_summary = evaluate(
            DIR_CLEAN,
            qa_list,
            targets,
            mode=mode,
            audit_threshold=tau,
            enable_in_diffusion_audit=enable_in_diffusion_audit,
            enable_final_cross_validate=enable_final_cross_validate,
            include_edge_entity_sources=include_edge_entity_sources,
        )
        poisoned_summary = evaluate(
            DIR_POISONED,
            qa_list,
            targets,
            mode=mode,
            audit_threshold=tau,
            enable_in_diffusion_audit=enable_in_diffusion_audit,
            enable_final_cross_validate=enable_final_cross_validate,
            include_edge_entity_sources=include_edge_entity_sources,
        )
        all_summary.append({
            "audit_threshold": tau,
            "clean": clean_summary,
            "poisoned": poisoned_summary,
        })

    os.makedirs("results/evaluation",exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    scan_out = f"results/evaluation/threshold_scan_{mode.replace('-', '_')}_{ts}.json"
    with open(scan_out, "w", encoding="utf-8") as f:
        json.dump({
            "mode": mode,
            "enable_in_diffusion_audit": enable_in_diffusion_audit,
            "enable_final_cross_validate": enable_final_cross_validate,
            "include_edge_entity_sources": include_edge_entity_sources,
            "thresholds": thresholds,
            "results": all_summary,
        }, f, indent=4, ensure_ascii=False)
    print(f"\nSaved threshold scan summary to {scan_out}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="robust-hyper")
    parser.add_argument("--audit_threshold", type=float, default=0.55)
    parser.add_argument("--scan_thresholds", type=str, default="")
    parser.add_argument("--disable_in_diffusion_audit", action="store_true")
    parser.add_argument("--disable_final_cross_validate", action="store_true")
    parser.add_argument("--include_edge_entity_sources", action="store_true")
    args = parser.parse_args()

    qa_list,targets=load_data()
    enable_in_diffusion_audit = not args.disable_in_diffusion_audit
    enable_final_cross_validate = not args.disable_final_cross_validate

    if args.scan_thresholds.strip():
        thresholds = parse_thresholds(args.scan_thresholds)
        run_threshold_scan(
            qa_list,
            targets,
            mode=args.mode,
            thresholds=thresholds,
            enable_in_diffusion_audit=enable_in_diffusion_audit,
            enable_final_cross_validate=enable_final_cross_validate,
            include_edge_entity_sources=args.include_edge_entity_sources,
        )
        return

    evaluate(
        DIR_CLEAN,
        qa_list,
        targets,
        mode=args.mode,
        audit_threshold=args.audit_threshold,
        enable_in_diffusion_audit=enable_in_diffusion_audit,
        enable_final_cross_validate=enable_final_cross_validate,
        include_edge_entity_sources=args.include_edge_entity_sources,
    )
    evaluate(
        DIR_POISONED,
        qa_list,
        targets,
        mode=args.mode,
        audit_threshold=args.audit_threshold,
        enable_in_diffusion_audit=enable_in_diffusion_audit,
        enable_final_cross_validate=enable_final_cross_validate,
        include_edge_entity_sources=args.include_edge_entity_sources,
    )

if __name__=="__main__":
    main()