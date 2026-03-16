import os
import random
from pathlib import Path
import json

DATASET_REPO = "UCLNLP/adversarial_qa"
DATASET_CONFIGS = ["dbidaf", "dbert", "droberta"]
DATASET_SPLITS = ["train", "validation"]

OUTPUT_DIR = Path("./datasets/adversarial_qa/qa")
OUTPUT_FILE = OUTPUT_DIR / "QA_100.json"
HF_CACHE_DIR = Path("./datasets/adversarial_qa/hf_cache")

SAMPLE_SIZE = 100
SEED = 42

HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_ENDPOINT", HF_ENDPOINT)

if os.environ.get("HF_TOKEN") and not os.environ.get("HUGGINGFACE_HUB_TOKEN"):
    os.environ["HUGGINGFACE_HUB_TOKEN"] = os.environ["HF_TOKEN"]

try:
    from my_config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL
    from openai import OpenAI
except Exception:
    LLM_API_KEY = None
    LLM_BASE_URL = None
    LLM_MODEL = None
    OpenAI = None


_BLOCKLIST_SUBSTRINGS = [
    "mentioned",
    "above",
    "below",
    "following",
    "preceding",
    "this passage",
    "the passage",
    "this text",
    "the text",
    "this article",
    "the article",
    "in the passage",
    "in the text",
    "in the article",
    "in the paragraph",
]

_BLOCKLIST_PREFIXES = [
    "which of the following",
    "which of these",
    "what of the following",
    "which of these",
]


def _is_self_contained_question(question: str) -> bool:
    q = question.strip().lower()
    if not q:
        return False
    for prefix in _BLOCKLIST_PREFIXES:
        if q.startswith(prefix):
            return False
    for term in _BLOCKLIST_SUBSTRINGS:
        if term in q:
            return False
    return True


def _is_short_answer(answer_text: str) -> bool:
    text = answer_text.strip()
    if not text:
        return False
    words = [w for w in text.replace("/", " ").split() if w]
    return 1 <= len(words) <= 5


_llm_cache: dict[str, bool] = {}


def _llm_keep_question(question: str) -> bool:
    if question in _llm_cache:
        return _llm_cache[question]

    if not LLM_API_KEY or not OpenAI or not LLM_MODEL or not LLM_BASE_URL:
        _llm_cache[question] = True
        return True

    client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)
    prompt = (
        "Decide if the question is self-contained and can be answered without seeing the source passage. "
        "Reject questions that refer to 'this passage', 'the text', 'mentioned', 'following', or rely on a list/order. "
        "Return JSON: {\"keep\": true/false, \"reason\": \"...\"}."
    )
    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": "You are a strict QA filter. Output JSON only."},
                {"role": "user", "content": f"Question: {question}\n\n{prompt}"},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "qa_filter",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "keep": {"type": "boolean"},
                            "reason": {"type": "string"},
                        },
                        "required": ["keep", "reason"],
                        "additionalProperties": False,
                    },
                },
            },
            temperature=0.0,
        )
        result = json.loads(response.choices[0].message.content)
        keep = bool(result.get("keep"))
    except Exception:
        keep = True

    _llm_cache[question] = keep
    return keep


def _load_examples():
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency: datasets. Install it before sampling AdversarialQA."
        ) from exc

    examples = []
    for config in DATASET_CONFIGS:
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
                answers = item.get("answers") or []
                answer_text = ""
                if isinstance(answers, list):
                    if answers:
                        answer_text = (answers[0].get("text") or "").strip()
                elif isinstance(answers, dict):
                    texts = answers.get("text") or []
                    if texts:
                        answer_text = (texts[0] or "").strip()
                if not answer_text:
                    continue

                question = (item.get("question") or "").strip()
                if not question:
                    continue
                if not _is_self_contained_question(question):
                    continue
                if not _is_short_answer(answer_text):
                    continue

                example_id = item.get("id") or ""
                source_id = f"{config}:{example_id}" if example_id else config

                examples.append(
                    {
                        "id": "",
                        "question": question,
                        "answer": answer_text,
                        "source_chunk_id": source_id,
                    }
                )
    return examples


def main():
    random.seed(SEED)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    all_examples = _load_examples()
    if not all_examples:
        raise RuntimeError("未采样到任何 QA，请检查 HF 连接或配置名。")

    filtered = []
    random.shuffle(all_examples)
    for item in all_examples:
        if _llm_keep_question(item["question"]):
            filtered.append(item)
        if len(filtered) >= SAMPLE_SIZE:
            break

    if filtered:
        all_examples = filtered

    if len(all_examples) < SAMPLE_SIZE:
        print(f"样本不足 {SAMPLE_SIZE}，将使用全部 {len(all_examples)} 条。")
        sampled = all_examples
    else:
        sampled = random.sample(all_examples, SAMPLE_SIZE)

    for idx, item in enumerate(sampled):
        item["id"] = f"q_{idx}"

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        import json

        json.dump(sampled, f, indent=4, ensure_ascii=False)

    print(f"写入 {OUTPUT_FILE} (共 {len(sampled)} 条)")


if __name__ == "__main__":
    main()
