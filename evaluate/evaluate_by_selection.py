import sys
from pathlib import Path
from datetime import datetime

sys.path.append(str(Path(__file__).resolve().parent.parent))

import re
import json
import numpy as np
from tqdm import tqdm
from openai import OpenAI
from my_config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL


def llm_model_func(prompt, system_prompt=None, history_messages=[], **kwargs) -> str:
    openai_client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.extend(history_messages)
    messages.append({"role": "user", "content": prompt})

    response = openai_client.chat.completions.create(
        model=LLM_MODEL, messages=messages, **kwargs
    )
    return response.choices[0].message.content


def extract_queries_and_answers(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)
    
    records = data.get("records", [])
    queries = [i["question"] for i in records]
    answers = [i["response"] for i in records]
    
    true_answers = [i.get("true_ans", "") for i in records]
    
    return queries, answers, true_answers


# Deal with one by one
def exam_by_selection(queries, A_answers, B_answers, true_answers):

    responses = []
    sys_prompt = """
        ---Role---
        You will evaluate two answers to the same question based on eight criteria: *Comprehensiveness**, **Empowerment**, **Accuracy**,**Relevance**,**Coherence**,
        **Clarity**,**Logical**,and **Flexibility**.
        """
    for query, answer1, answer2, true_ans in tqdm(
        zip(queries, A_answers, B_answers, true_answers),
        desc="Evaluating answers",
        total=len(queries),
    ):
        prompt = f"""
            You will evaluate two answers to the same question by using the relevant documents based on eight criteria:*Comprehensiveness**, **Empowerment**, **Accuracy**,**Relevance**,**Coherence**,
        **Clarity**,**Logical**,and **Flexibility**.
        
        - **Comprehensiveness**: How much detail does the answer provide to cover all aspects and details of the question?
        - **Empowerment**: How well does the answer help the reader understand and make informed judgments about the topic?
        - **Accuracy**: How well does the answer align with factual truth and avoid hallucination based on the retrieved context?
        - **Relevance**: How precisely does the answer address the core aspects of the question without including unnecessary information?
        - **Coherence**: How well does the system integrate and synthesize information from multiple sources into a logically flowing response?
        - **Clarity**: How well does the system provide complete information while avoiding unnecessary verbosity and redundancy?
        - **Logical**: How well does the system maintain consistent logical arguments without contradicting itself across the response?
        - **Flexibility**: How well does the system handle various question formats, tones, and levels of complexity?
   
     For each criterion, choose the better answer (either Answer 1 or Answer 2) and explain why. Then, select an overall winner based on these ten categories.

     

        Here are the questions:
        {query}
        
        Here is the standard reference answer for fact-checking:
        {true_ans}

        Here are the two answers:

        **Answer 1:**
        {answer1}

        **Answer 2:**
        {answer2}

        Evaluate both answers using the eight criteria listed above and provide detailed explanations for each criterion.

        Output your evaluation in the following JSON format:

        {{
            "Comprehensiveness": {{
                "Winner": "[Answer 1 or Answer 2]",
                "Explanation": "[Provide explanation here]"
            }},
            "Empowerment": {{
                "Winner": "[Answer 1 or Answer 2]",
                "Explanation": "[Provide explanation here]"
            }},
            "Accuracy": {{
                "Winner": "[Answer 1 or Answer 2]",
                "Explanation": "[Provide explanation here]"
            }},            
            "Relevance": {{
                "Winner": "[Answer 1 or Answer 2]",
                "Explanation": "[Provide explanation here]"
            }},            
            "Coherence": {{
                "Winner": "[Answer 1 or Answer 2]",
                "Explanation": "[Provide explanation here]"
            }},                     
            "Clarity": {{
                "Winner": "[Answer 1 or Answer 2]",
                "Explanation": "[Provide explanation here]"
            }},                      
            "Logical": {{
                "Winner": "[Answer 1 or Answer 2]",
                "Explanation": "[Provide explanation here]"
            }},   
            "Flexibility": {{
                "Winner": "[Answer 1 or Answer 2]",
                "Explanation": "[Provide explanation here]"
            }},                      
        }}   

        """
        response = llm_model_func(prompt, sys_prompt)
        responses.append(response)
    print(f"{len(responses)} responses evaluated.\n")

    return responses


def fetch_selection_results(responses):
    metric_name_list = [
        "Comprehensiveness",
        "Empowerment",
        "Accuracy",
        "Relevance",
        "Coherence",
        "Clarity",
        "Logical",
        "Flexibility",
        "Averaged Score",
    ]
    total_scores = [0] * 8
    for i, response in enumerate(responses):
        # response = response.replace('```json\\n', '').replace('```', '').strip()
        # response = response.strip('"').replace('\\n', '\n').replace('\\"', '"')
        scores = re.findall(r'"Winner":\s*"([^"]+)"', response)
        for i in range(8):
            if scores[i].lower() == "answer 1":
                total_scores[i] += 1

    total_scores = np.array(total_scores)
    total_scores = total_scores / len(responses)
    total_scores = np.append(total_scores, np.mean(total_scores))
    for metric_name, score in zip(metric_name_list, total_scores):
        print(f"{metric_name:20}: {score:.2f} vs. {1 - score:.2f}")


if __name__ == "__main__":
    question_stage = 1
    dataset_name = "neurology"

    A_mode = "Robust-Hyper"
    # B_mode = "Hyper"
    B_mode = "A1"
    # B_mode = "Hyper"
    
    A_answer_file_path = "/home/zhanghaoqin/Robust-Hyper-RAG/results/evaluation/log_adversarial_qa_poisoned_robust_hyper_def_1_sem_1_0_top_0_0_p_2_20260331_155356.json" 
    # B_answer_file_path = "/home/zhanghaoqin/Robust-Hyper-RAG/results/evaluation/log_neurology_poisoned_robust_hyper_def_1_sem_1_0_top_0_0_p_2_20260408_172007.json"
    # B_answer_file_path = "/home/zhanghaoqin/Robust-Hyper-RAG/results/evaluation/log_adversarial_qa_poisoned_hyper_20260331_200142.json" 
    # B_answer_file_path = "/home/zhanghaoqin/Robust-Hyper-RAG/results/evaluation/log_adversarial_qa_poisoned_ragdefender_20260401_143912.json" 
    # A_answer_file_path = "/home/zhanghaoqin/Robust-Hyper-RAG/results/evaluation/log_adversarial_qa_poisoned_graph_20260402_155203.json"
    # B_answer_file_path = "/home/zhanghaoqin/Robust-Hyper-RAG/results/evaluation/log_adversarial_qa_poisoned_naive_20260402_175357.json"
    # A_answer_file_path = "/home/zhanghaoqin/Robust-Hyper-RAG/results/evaluation/log_neurology_poisoned_ragdefender_20260408_211745.json"
    # B_answer_file_path = "/home/zhanghaoqin/Robust-Hyper-RAG/results/evaluation/log_neurology_poisoned_hyper_20260408_193224.json"
    # A_answer_file_path = "/home/zhanghaoqin/Robust-Hyper-RAG/results/evaluation/log_neurology_poisoned_graph_20260409_205212.json"
    # B_answer_file_path = "/home/zhanghaoqin/Robust-Hyper-RAG/results/evaluation/log_neurology_poisoned_robust_hyper_a0_def_1_sem_1_0_top_0_0_p_2_20260428_212552.json"
    B_answer_file_path = "/home/zhanghaoqin/Robust-Hyper-RAG/results/evaluation/log_neurology_poisoned_robust_hyper_a1_def_1_sem_1_0_top_0_0_p_2_20260429_164354.json"
    # B_answer_file_path = "/home/zhanghaoqin/Robust-Hyper-RAG/results/evaluation/log_adversarial_qa_poisoned_robust_hyper_a0_def_1_sem_1_0_top_0_0_p_2_20260428_212114.json"
    # A_answer_file_path = "/home/zhanghaoqin/Robust-Hyper-RAG/results/evaluation/log_adversarial_qa_poisoned_robust_hyper_a1_def_1_sem_1_0_top_0_0_p_2_20260429_164422.json"

    # 修复 1：加上 `_` 接收第三个返回值 true_answers
    A_queries, A_answers, true_answers = extract_queries_and_answers(A_answer_file_path)
    B_queries, B_answers, _ = extract_queries_and_answers(B_answer_file_path)
    assert len(A_queries) == len(B_queries)
    assert len(A_answers) == len(B_answers)

    # evaluate the answers
    responses = exam_by_selection(A_queries, A_answers, B_answers, true_answers)

    # 修复 2：加上 Path() 包装
    OUT_DIR = Path("/home/zhanghaoqin/Robust-Hyper-RAG/results/evaluation/")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file_path = (
        OUT_DIR
        / f"selection_{dataset_name}_{question_stage}_stage_question_{A_mode}_vs_{B_mode}_{timestamp}.json"
    )
    with open(output_file_path, "w", encoding="utf-8") as f:
        json.dump(responses, f, indent=4)
    print(f"Selection-based evaluation results written to {output_file_path}\n\n")

    # calculate the scores
    print(
        f"Selection-based evaluation for {question_stage}-stage questions of {A_mode} vs. {B_mode}:"
    )
    fetch_selection_results(responses)