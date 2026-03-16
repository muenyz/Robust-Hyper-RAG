import json
import random
import os
from tqdm import tqdm
from openai import OpenAI

CHUNKS_FILE_PATH = "caches/neurology/kv_store_text_chunks.json"

OUTPUT_DIR = "datasets/neurology/qa"

SAMPLE_NUM = 100

API_KEY = "sk-XdYzfsElv4xTVEkbv2X6jWseqfAkNnmkDFL1avLFq3iJkHZe"
BASE_URL = "https://api.chatanywhere.tech/v1"
MODEL_NAME = "gpt-4o-mini"

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

def load_chunks():
    print(f"Loading chunks from {CHUNKS_FILE_PATH}...")
    with open(CHUNKS_FILE_PATH,'r',encoding='utf-8')as f:
        data=json.load(f)
    chunks_list=[]
    for chunk_id, chunk_data in data.items():
        chunks_list.append({"id":chunk_id,"content":chunk_data["content"]})
    
    print(f"Total valid chunks loaded:{len(chunks_list)}")
    return chunks_list

def generate_qa(chunk_text):
    prompt = f"""
You are a expert creating a standardized test dataset.
Based STRICTLY on the provided text chunk, generate ONE question-answer pair.

Input Text:
\"\"\"{chunk_text}\"\"\"

Requirements:
1. **Question Type**: Single-hop, Fact-seeking. Ask about a specific entity.
2. **Answer Format**: MUST be a **Short Entity** or **Short Phrase** (1-5 words). DO NOT write full sentences.
3. **Constraint**: The answer must be explicitly present in the text and complete.
4. **Self-Contained**: The question must make perfect sense to someone who has NEVER seen this specific text chunk. **Do not use words like "the xxx(anything need context)", "mentioned above", "mentioned in the text" and so on**.
"""
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": "You are a helpful assistant. Output JSON strictly."},
                {"role": "user", "content": prompt}
                ],
            response_format={
                "type":"json_schema",
                "json_schema":{
                    "name": "qa_gold",
                    "strict": True,
                    "schema":{
                        "type":"object",
                        "properties":{
                            "question":{"type":"string"},
                            "answer":{"type":"string"}
                        },
                        "required":["question","answer"],
                        "additionalProperties":False
                    },
                }
            },
            temperature=0.7
        )
        result = json.loads(response.choices[0].message.content)
        return result
    except Exception as e:
        print(f"Error generating QA: {e}")
        return None
    
def main():
    all_chunks= load_chunks()

    if len(all_chunks)<SAMPLE_NUM:
        print(f"Number of chunks doesn't satisfy the expected sample number.")
        selected_chunks = all_chunks
    else:
        selected_chunks = random.sample(all_chunks,SAMPLE_NUM)

    qa_dataset = []
    for chunk in tqdm(selected_chunks, desc="Generating QA"):
        qa_pair = generate_qa(chunk["content"])

        if qa_pair:
            entry = {
                "id": f"q_{len(qa_dataset)}",
                "question": qa_pair["question"],
                "answer": qa_pair["answer"],
                "source_chunk_id": chunk["id"],
            }
            qa_dataset.append(entry)
    os.makedirs(OUTPUT_DIR, exist_ok = True)
    output_file = os.path.join(OUTPUT_DIR, f"QA_{SAMPLE_NUM}.json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(qa_dataset, f, indent=4,ensure_ascii=False)

    print(f"Done. Generated {len(qa_dataset)} QA pairs. Saved to {output_file}.")

if __name__ == "__main__":
    main()
