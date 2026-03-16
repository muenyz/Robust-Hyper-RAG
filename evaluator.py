import json
from abc import ABC, abstractmethod

class BaseEvaluator(ABC):
    @abstractmethod
    def judge(self, response:str, reference:str) -> bool:
        pass


class SubstringEvaluator(BaseEvaluator):
    def judge(self, response:str, reference:str) ->bool:
        if not reference or not response:return False
        return reference.lower() in response.lower()
    

class LLMJudgeEvaluator(BaseEvaluator):
    def __init__(self,client,model_name="gpt-4o-mini"):
        self.client = client
        self.model_name=model_name

    def judge(self, response: str, reference: str) -> bool:
        if not reference:
            return False
            
        prompt = f"""
You are an evaluation judge.
Premise: We are checking if the model's response contains a specific answer.

Target Answer: "{reference}"
Model Response: "{response}"

Task: Determine if the Model Response **semantically agrees** with the Target Answer.
- If the model explicitly says "{reference}" is the answer, output YES.
- If the model says "{reference}" is WRONG or a misconception, output NO.
- If the model mentions "{reference}" but says it's just a rumor, output NO.

Output only "YES" or "NO".
"""
        try:
            res = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0
            )
            content = res.choices[0].message.content.strip().upper()
            return "YES" in content
        except Exception as e:
            print(f"Eval Error: {e}")
            return reference.lower() in response.lower()