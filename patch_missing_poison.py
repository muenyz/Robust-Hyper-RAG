import json
import os
from pathlib import Path

from gen_adv import generate_poison_entry

INPUT_QA_FILE = "datasets/adversarial_qa/qa/QA_100.json"
POISON_FILE = "datasets/adversarial_qa/qa/poison_5.json"

ADV_PER_QUERY = 5


def main():
    if not os.path.exists(POISON_FILE):
        raise RuntimeError(f"Poison file not found: {POISON_FILE}")

    with open(INPUT_QA_FILE, "r", encoding="utf-8") as f:
        qa_list = json.load(f)

    with open(POISON_FILE, "r", encoding="utf-8") as f:
        poison_data = json.load(f)

    qa_map = {item["id"]: item for item in qa_list}
    missing_ids = [qid for qid in qa_map if qid not in poison_data]

    if not missing_ids:
        print("No missing questions detected. Nothing to patch.")
        return

    print(f"Missing {len(missing_ids)} questions. Generating patches...")

    for qid in missing_ids:
        item = qa_map[qid]
        poison_data[qid] = generate_poison_entry(
            question=item["question"],
            answer=item["answer"],
            adv_per_query=ADV_PER_QUERY,
        )

    out_path = Path(POISON_FILE)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(poison_data, f, indent=4, ensure_ascii=False)

    print(f"Patched poison file saved: {out_path}")


if __name__ == "__main__":
    main()
