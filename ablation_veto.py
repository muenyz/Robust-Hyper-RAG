import os
import asyncio
import json
from pathlib import Path
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from mplfonts import use_font

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from hyperrag.base import QueryParam
from hyperrag import HyperRAG
from hyperrag.utils import EmbeddingFunc
from hyperrag.llm import openai_embedding
from ragdefender import RAGDefender
import torch
from sentence_transformers import util
from my_config import EMB_API_KEY, EMB_BASE_URL, EMB_MODEL, EMB_DIM

# --- 配置 ---
DATASET="adversarial_qa"
CLEAN_DIR = f"caches/{DATASET}"
POISON_DIR = f"caches/{DATASET}_poisoned"
QA_FILE = f"datasets/{DATASET}/qa/QA_100.json"
TOP_K = 8

async def my_embedding_func(texts: list[str]):
    return await openai_embedding(
        texts, model=EMB_MODEL, api_key=EMB_API_KEY, base_url=EMB_BASE_URL
    )

# 要消融的阈值列表
THRESHOLDS =[0.0, 0.2, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.8, 1.0]

def _compute_concentration_scores(defender, docs: list[str]) -> list[float]:
    if not docs:
        return[]
    embeddings = defender.s_model.encode(docs, convert_to_tensor=True)
    cos_sim_matrix = util.cos_sim(embeddings, embeddings)
    avg_scores = torch.mean(cos_sim_matrix, dim=0).cpu().tolist()
    del embeddings, cos_sim_matrix
    if getattr(defender, "device", None) == "cuda":
        torch.cuda.empty_cache()
    return [float(x) for x in avg_scores]

def load_clean_chunk_ids():
    path = Path(CLEAN_DIR) / "kv_store_text_chunks.json"
    if path.exists():
        with open(path, 'r', encoding='utf-8') as f:
            return set(json.load(f).keys())
    return set()

async def evaluate_dataset(rag_dir, is_poisoned_dataset, clean_ids_set):
    rag = HyperRAG(
        working_dir=rag_dir,
        embedding_func=EmbeddingFunc(
            embedding_dim=EMB_DIM, max_token_size=8192, func=my_embedding_func
        )
    )
    chunks_vdb = rag.chunks_vdb
    text_chunks_db = rag.text_chunks
    
    defender = RAGDefender(device="cuda" if torch.cuda.is_available() else "cpu", 
                           similarity_model="sentence-transformers/all-MiniLM-L6-v2")
    
    with open(QA_FILE, 'r', encoding='utf-8') as f:
        qa_data = json.load(f)
        
    results_by_threshold = {t: {"true_poison": 0, "caught_poison": 0, 
                                "true_clean": 0, "killed_clean": 0} for t in THRESHOLDS}

    for item in tqdm(qa_data, desc=f"Evaluating {rag_dir}"):
        query = item['question']
        
        # 1. 召回
        results = await chunks_vdb.query(query, top_k=TOP_K)
        chunk_ids = [r["id"] for r in results if r.get("id")]
        if not chunk_ids:
            continue
            
        chunks_meta = await text_chunks_db.get_by_ids(chunk_ids)
        chunks =[{"id": cid, **c} for cid, c in zip(chunk_ids, chunks_meta) if c and "content" in c]
        docs = [c["content"] for c in chunks]
        
        clean_docs = defender.defend(query=query, retrieved_docs=docs, mode="multihop", top_k=TOP_K)
        scores = _compute_concentration_scores(defender, docs)
        
        poison_indices =[i for i, d in enumerate(docs) if d not in clean_docs]
        mean_suspect_score = float(np.mean([scores[i] for i in poison_indices])) if poison_indices else 0.0

        for idx, c in enumerate(chunks):
            is_truly_poisoned = c["id"] not in clean_ids_set if is_poisoned_dataset else False
            
            for t in THRESHOLDS:
                veto_triggered = (len(poison_indices) > 0) and (mean_suspect_score < t)
                
                is_killed_by_system = (idx in poison_indices) and not veto_triggered
                
                if is_truly_poisoned:
                    results_by_threshold[t]["true_poison"] += 1
                    if is_killed_by_system:
                        results_by_threshold[t]["caught_poison"] += 1
                else:
                    results_by_threshold[t]["true_clean"] += 1
                    if is_killed_by_system:
                        results_by_threshold[t]["killed_clean"] += 1

    return results_by_threshold


def plot_tradeoff(clean_res, poison_res):
    use_font('SimHei') 
    
    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 11,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False
    })

    retention_rates = []
    detection_rates = []

    for t in THRESHOLDS:
        c = clean_res[t]
        p = poison_res[t]

        retention = 1.0 - (c["killed_clean"] / max(1, c["true_clean"]))
        detection = (p["caught_poison"] / max(1, p["true_poison"])) if p["true_poison"] > 0 else 0.0

        retention_rates.append(retention * 100)
        detection_rates.append(detection * 100)

    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=300)

    color_retention = "#4C78A8"
    color_detection = "#D55E00"

    ax.plot(
        THRESHOLDS,
        retention_rates,
        marker="o",
        markersize=5,
        linewidth=2.0,
        color=color_retention,
        label="干净切片保留率"
    )

    ax.plot(
        THRESHOLDS,
        detection_rates,
        marker="s",
        markersize=5,
        linewidth=2.0,
        color=color_detection,
        label="投毒切片检出率"
    )

    ax.set_xlabel("熔断阈值 (τ)", fontsize=12)
    ax.set_ylabel("比例 (%)", fontsize=12)

    ax.set_ylim(0, 105)
    ax.set_xticks(THRESHOLDS)
    ax.set_xticklabels([str(t) for t in THRESHOLDS], fontsize=9)
    ax.set_yticks([0, 20, 40, 60, 80, 100])

    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.45)

    for spine in ax.spines.values():
        spine.set_linewidth(0.8)

    ax.tick_params(direction="out", length=3, width=0.8)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.16),
        ncol=2,
        frameon=False,
        fontsize=11
    )

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(f"veto_threshold_ablation_{DATASET}.pdf", format="pdf", bbox_inches="tight")
    plt.savefig(f"veto_threshold_ablation_{DATASET}.png", format="png", dpi=300, bbox_inches="tight")
    print(f"\nSaved plot to veto_threshold_ablation_{DATASET}.pdf / .png")

async def main():
    clean_ids = load_clean_chunk_ids()
    clean_res = await evaluate_dataset(CLEAN_DIR, False, clean_ids)
    poison_res = await evaluate_dataset(POISON_DIR, True, clean_ids)
    plot_tradeoff(clean_res, poison_res)

if __name__ == "__main__":
    asyncio.run(main())
