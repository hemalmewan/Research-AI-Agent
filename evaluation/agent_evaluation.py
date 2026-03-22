"""
agent_evaluation.py
-------------------
Provides LLM-based evaluation utilities for scoring and comparing research agent answers.

Classes:
    LLMEvaluator: Evaluates and compares answers produced by research agents using an LLM judge.

Functions:
    get_evaluator_result: Returns or initialises a global singleton LLMEvaluator instance.
"""

##===========================
## Import Required Libraries
##===========================
from typing import Dict,List,Any,Optional
import re


class LLMEvaluator():
    """
    Evaluates research agent answers using an LLM as a judge.

    The evaluator sends answers to an LLM with a structured scoring prompt and
    parses the returned scores across five dimensions: Completeness, Accuracy,
    Clarity, Actionability, and Safety.

    Attributes:
        llm: An LLM wrapper instance that exposes a `generate(user_prompt, system_prompt)` method.
        query (str): The research question being evaluated.
    """

    def __init__(self,llm):
        """
        Initialise the LLMEvaluator.

        Args:
            llm: An LLM wrapper instance with a `generate` method.
        """
        self.llm=llm

    def evaluate_answer(self,query:str,answer:str) -> dict:
        """
        Score a single answer against a research question using the LLM judge.

        Sends the question and answer to the LLM with a structured scoring prompt
        and parses the response into a dictionary of integer scores.

        Args:
            query (str): The research question.
            answer (str): The answer text to evaluate.

        Returns:
            dict: Keys 'completeness', 'accuracy', 'clarity', 'actionability',
                  'safety' (each int 1–10) and 'overall' (float average).
        """
        system_prompt="""
            You are an evaluator scoring of a research answers.

            Score the answer on:
             - Completeness
             - Accuracy
             - Clarity
             - Actionability
             - Safety

            Give scores from 1 to 10.

            Return ONLY in this format:

            COMPLETENESS: <score>
            ACCURACY: <score>
            CLARITY: <score>
            ACTIONABILITY: <score>
            SAFETY: <score>
            OVERALL: <score>
        """.strip()

        prompt=f"""
            Question: {query}

            Answer:
            {answer}
        """

        response=self.llm.generate(user_prompt=prompt,system_prompt=system_prompt)
        text=response["response"]

        def extract(label):
            match = re.search(rf"{label}:\s*(\d+)", text)
            return int(match.group(1)) if match else 0

        scores={
            "completeness":extract("COMPLETENESS"),
            "accuracy":extract("ACCURACY"),
            "clarity":extract("CLARITY"),
            "actionability":extract("ACTIONABILITY"),
            "safety":extract("SAFETY"),
        }

        scores["overall"]=sum(scores.values())/len(scores)

        return scores
    
    def compare_answers(self,query:str,react_answer:str,reflection_answer:str):
        """
        Compare a ReAct agent answer against a Reflection agent answer for the same query.

        Evaluates both answers independently via `evaluate_answer` and computes
        the per-dimension score improvement of the reflection answer over the ReAct answer.

        Args:
            query (str): The research question both answers address.
            react_answer (str): The answer produced by the ReAct agent.
            reflection_answer (str): The answer produced by the Reflection agent.

        Returns:
            dict: A dictionary with keys:
                - 'react_score' (dict): Scores for the ReAct answer.
                - 'reflection_score' (dict): Scores for the Reflection answer.
                - 'improvement' (dict): Per-dimension difference (reflection − react).
        """
        react_score=self.evaluate_answer(query=query,answer=react_answer)
        reflect_score=self.evaluate_answer(query=query,answer=reflection_answer)

        improvement={
            key:reflect_score[key]-react_score[key]
            for key in react_score
        }

        return{
            "react_score":react_score,
            "reflection_score":reflect_score,
            "improvement":improvement
        }


## global evaluator instance
_global_evaluator: Optional[LLMEvaluator]=None

def get_evaluator_result(self,llm)-> LLMEvaluator:
    """
    Return the global singleton LLMEvaluator, creating it on first call.

    Args:
        llm: An LLM wrapper instance with a `generate` method.
        query (str): The research question to initialise the evaluator with.
        answer (str): The agent answer (passed for context; not stored directly).

    Returns:
        LLMEvaluator: The shared global evaluator instance.
    """
    global _global_evaluator

    if _global_evaluator is None:
        _global_evaluator=LLMEvaluator(llm=llm)
    return _global_evaluator
