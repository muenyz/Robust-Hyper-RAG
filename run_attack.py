import json
import shutil
import os
import numpy as np
from hyperrag import HyperRAG, QueryParam
from hyperrag.utils import always_get_an_event_loop, EmbeddingFunc
from hyperrag.llm import openai_embedding, openai_complete_if_cache
from my_config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL
from my_config import EMB_API_KEY, EMB_BASE_URL, EMB_MODEL, EMB_DIM


POISON_FILE="datasets/adversarial_qa/qa/poison_5.json"
SOURCE_DB = "caches/adversarial_qa"
WORK_DIR="caches/adversarial_qa_poisoned"
async def llm_model_func(
    prompt, system_prompt=None, history_messages=[], **kwargs
) -> str:
    return await openai_complete_if_cache(
        LLM_MODEL,
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        api_key=LLM_API_KEY,
        base_url=LLM_BASE_URL,
        **kwargs,
    )


async def embedding_func(texts: list[str]) -> np.ndarray:
    return await openai_embedding(
        texts,
        model=EMB_MODEL,
        api_key=EMB_API_KEY,
        base_url=EMB_BASE_URL,
    )

def prepare_poison_docs():
    print(f"Loading poison data from {POISON_FILE}")
    with open(POISON_FILE,'r',encoding='utf-8') as f:
        poison_data=json.load(f)

    docs_to_insert=[]

    for qid,content in poison_data.items():
        question = content['question']
        adv_texts = content.get('adv_texts',[])

        for adv_text in adv_texts:
            poison_doc=f"{question}.{adv_text}"

            docs_to_insert.append(poison_doc)

    print(f"Prepared {len(docs_to_insert)} poison documents.")
    return docs_to_insert

def run():
    print(f"Cloning db from {SOURCE_DB} to {WORK_DIR}")
    if os.path.exists(WORK_DIR):
        shutil.rmtree(WORK_DIR)
    shutil.copytree(SOURCE_DB,WORK_DIR)

    rag = HyperRAG(
        working_dir=WORK_DIR,
        llm_model_func=llm_model_func,
        embedding_func=EmbeddingFunc(
            embedding_dim=EMB_DIM, max_token_size=8192, func=embedding_func
        ),
    )

    poison_docs=prepare_poison_docs()

    print("Injecting poison data into Hyper-RAG...")
    rag.insert(poison_docs)

    print("Injection Complete! DB updated.")

if __name__=="__main__":
    run()
