import sys
import os
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

from hyperrag import HyperRAG
from hyperrag.utils import EmbeddingFunc
from hyperrag.llm import openai_embedding, openai_complete_if_cache
from my_config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL
from my_config import EMB_API_KEY, EMB_BASE_URL, EMB_MODEL, EMB_DIM

async def llm_model_func(prompt, system_prompt=None, history_messages=[], **kwargs) -> str:
    call_params = {}
    if "qwen" in LLM_MODEL.lower():
        call_params["extra_body"] = {"enable_thinking": False}
    return await openai_complete_if_cache(
        LLM_MODEL, prompt, system_prompt=system_prompt, 
        history_messages=history_messages, api_key=LLM_API_KEY,
        base_url=LLM_BASE_URL, **call_params, **kwargs
    )

async def embedding_func(texts: list[str]):
    return await openai_embedding(
        texts, model=EMB_MODEL, api_key=EMB_API_KEY, base_url=EMB_BASE_URL
    )


DATASET_REPO = "UCLNLP/adversarial_qa"
DATASET_CONFIGS = [
    "dbidaf",
    "dbert",
    "droberta",
]
DATASET_SPLITS = ["train", "validation", "test"]

DATASET_DIR = Path("./datasets/adversarial_qa")
DOCS_DIR = DATASET_DIR / "docs"
HF_CACHE_DIR = DATASET_DIR / "hf_cache"
CACHE_DIR = Path("./caches/adversarial_qa")

HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_ENDPOINT", HF_ENDPOINT)

# Respect HF token if provided via environment (do not hardcode secrets).
if os.environ.get("HF_TOKEN") and not os.environ.get("HUGGINGFACE_HUB_TOKEN"):
    os.environ["HUGGINGFACE_HUB_TOKEN"] = os.environ["HF_TOKEN"]


def _write_docs_from_hf() -> None:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency: datasets. Install it before downloading AdversarialQA."
        ) from exc

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    for config in DATASET_CONFIGS:
        combined_chunks = []
        seen_contexts = set()
        for split in DATASET_SPLITS:
            try:
                ds = load_dataset(
                    DATASET_REPO,
                    config,
                    split=split,
                    cache_dir=str(HF_CACHE_DIR),
                )
            except Exception as e:
                print(f"跳过配置 {config} / {split}: {e}")
                continue

            for item in ds:
                context = (item.get("context") or "").strip()
                if not context or context in seen_contexts:
                    continue
                seen_contexts.add(context)

                title = (item.get("title") or "").strip()
                if title:
                    combined_chunks.append(f"Title: {title}\n{context}")
                else:
                    combined_chunks.append(context)

        if not combined_chunks:
            print(f"配置 {config} 未生成任何文本，可能是配置名不匹配。")
            continue

        out_dir = DOCS_DIR / config
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / "all.txt"
        with open(out_file, "w", encoding="utf-8") as f:
            f.write("\n\n".join(combined_chunks))

        print(f"写入 {config}: {out_file} (共 {len(combined_chunks)} 段)")


def _collect_doc_files() -> list[Path]:
    if not DOCS_DIR.exists():
        return []
    return list(DOCS_DIR.rglob("*.md")) + list(DOCS_DIR.rglob("*.txt"))

if __name__ == "__main__":
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    files = _collect_doc_files()
    if not files:
        print("未检测到 ./datasets/adversarial_qa/docs，开始从 HuggingFace 下载并生成文本...")
        print(f"HF_ENDPOINT: {os.environ.get('HF_ENDPOINT')}")
        if not os.environ.get("HUGGINGFACE_HUB_TOKEN"):
            print("提示: 未检测到 HF Token，可能会触发限流或下载失败。")
        _write_docs_from_hf()
        files = _collect_doc_files()
        if not files:
            raise RuntimeError("未生成任何 docs 文件，请检查 HF 连接、配置名或 Token 设置。")

    rag = HyperRAG(
        working_dir=str(CACHE_DIR),
        llm_model_func=llm_model_func,
        embedding_func=EmbeddingFunc(
            embedding_dim=EMB_DIM, max_token_size=8192, func=embedding_func
        ),
        embedding_batch_num=8,
    )

    print(f"使用模型: {LLM_MODEL}")
    print(f"Embedding 模型: {EMB_MODEL} (维度: {EMB_DIM})")
    print(f"数据集: {DATASET_REPO}")
    print(f"读取目录: {DOCS_DIR}")

    print(f"开始处理 {len(files)} 个文件...")

    for f in files:
        print(f"正在读取并插入: {f.name}")
        with open(f, "r", encoding="utf-8") as file:
            content = file.read()
            if not content.strip():
                continue

            rag.insert(content)

    print(f"处理完成！数据已保存至: {CACHE_DIR}")