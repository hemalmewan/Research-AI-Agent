"""
reflection_agent.py
===================
Implements a self-improving Reflection Agent for the Research AI Assistant.

The agent refines an answer through an iterative Draft → Critique → Revise
cycle. After each critique step the agent optionally assesses whether the
answer is already sufficient, allowing early termination before reaching the
maximum iteration limit.

Reflection cycle overview:
    1. **Draft**    — generate an initial answer to the user's question using
                      ``_DRAFT_SYSTEM_PROMPT``.
    2. **Critique** — identify weaknesses, gaps, or inaccuracies in the
                      current answer using ``_CRITIQUE_SYSTEM_PROMPT``.
    3. **Assess**   — (multi-iteration mode only) determine whether the
                      critique signals that the answer is already sufficient;
                      if so, stop early.
    4. **Revise**   — produce an improved answer that addresses the critique
                      using ``_REVISE_SYSTEM_PROMPT``.

Classes:
    ReflectionAgent: Orchestrates the full reflection loop.

Dependencies:
    prompts.system_prompts (_DRAFT_SYSTEM_PROMPT, _CRITIQUE_SYSTEM_PROMPT,
    _REVISE_SYSTEM_PROMPT), an LLM client with a
    ``generate(prompt, system_prompt) -> dict`` method.
"""

##============================
## Import Required Libraries
##============================
import time
from typing import Dict,Any

##====================================
## Import user define python modules
##====================================
from prompts.system_prompts import _DRAFT_SYSTEM_PROMPT,_CRITIQUE_SYSTEM_PROMPT,_REVISE_SYSTEM_PROMPT

class ReflectionAgent:
    """
    Self-improving agent that refines answers through iterative
    critique and revision cycles.

    Given a user query the agent first produces a draft answer, then
    repeatedly critiques and revises it until either the answer is judged
    sufficient (via ``assess_critique``) or ``max_iterations`` is reached.

    An external answer (e.g. from a ReAct agent) can be injected as the
    starting point instead of generating a new draft, making this agent
    composable as a post-processing refinement step.

    Attributes:
        llm: LLM client exposing a ``generate(prompt, system_prompt) -> dict``
            method that returns ``response``, ``total_tokens``, and
            ``latency_ms``.
        max_iterations (int): Maximum number of Critique → Revise cycles.
            When set to 1 the assess step is skipped. Default is 1.
    """

    def __init__(self,llm,max_iterations:int=1):
        """
        Initialise the ReflectionAgent.

        Args:
            llm: LLM client with a ``generate(prompt, system_prompt)`` method.
            max_iterations (int): Number of Critique → Revise cycles to run.
                Defaults to 1 (single-pass reflection, no assess step).
        """
        self.llm=llm
        self.max_iterations=max_iterations
    

    def draft(self,query:str) -> Dict[str,Any]:
        """
        Generate an initial answer for the user's question.

        Calls the LLM with the raw query and ``_DRAFT_SYSTEM_PROMPT``.
        The resulting answer serves as the starting point for subsequent
        critique and revision cycles.

        Args:
            query (str): The user's research question.

        Returns:
            Dict[str, Any]:
                - 'draft' (str): The initial generated answer.
                - 'tokens' (int): Total tokens consumed by this LLM call.
                - 'latency_ms' (int): Latency of the LLM call in milliseconds.
        """

        response=self.llm.generate(query,_DRAFT_SYSTEM_PROMPT)

        return{
            "draft":response["response"],
            "tokens":response["total_tokens"],
            "total_cost":response["total_cost"],
            "latency_ms":response["latency_ms"]
        }
    
    def critique(
        self,
        query:str,
        draft_text:str) -> Dict[str,Any]:
        """
        Evaluate the current draft and identify areas for improvement.

        Calls the LLM with a prompt that presents the original question
        alongside the draft answer, instructing it via ``_CRITIQUE_SYSTEM_PROMPT``
        to highlight weaknesses, gaps, factual issues, or unclear reasoning.

        Args:
            query (str): The original user question.
            draft_text (str): The current draft answer to be critiqued.

        Returns:
            Dict[str, Any]:
                - 'critique' (str): Detailed feedback on the draft.
                - 'tokens' (int): Total tokens consumed by this LLM call.
                - 'latency_ms' (int): Latency of the LLM call in milliseconds.
        """

        prompt=f"""
          Question:
          {query}

          Draft Answer:
          {draft_text}
        
          Provide critique:
        """

        response=self.llm.generate(prompt,_CRITIQUE_SYSTEM_PROMPT)

        return{
            "critique":response["response"],
            "tokens":response["total_tokens"],
            "total_cost":response["total_cost"],
            "latency_ms":response["latency_ms"]
        }
    
    def revise(
        self,
        query:str,
        draft_text:str,
        critique_text:str) -> Dict[str,Any]:
        """
        Produce an improved answer by addressing the critique.

        Calls the LLM with a prompt containing the original question, the
        current draft, and the critique feedback, instructing it via
        ``_REVISE_SYSTEM_PROMPT`` to produce a refined, higher-quality answer.

        Args:
            query (str): The original user question.
            draft_text (str): The current draft answer to be improved.
            critique_text (str): Critique feedback from the ``critique`` step.

        Returns:
            Dict[str, Any]:
                - 'revised' (str): The improved answer incorporating the critique.
                - 'tokens' (int): Total tokens consumed by this LLM call.
                - 'latency_ms' (int): Latency of the LLM call in milliseconds.
        """

        prompt=f"""
            Question:
            {query}

            Draft:
            {draft_text}

            Critique:
            {critique_text}
        
            Improved Answer:
        """

        response=self.llm.generate(prompt,_REVISE_SYSTEM_PROMPT)

        return{
            "revised":response["response"],
            "tokens":response["total_tokens"],
            "total_cost":response["total_cost"],
            "latency_ms":response["latency_ms"]
        }
    
    def assess_critique(self,
        query:str,
        draft_text:str,
        critique_text:str) -> Dict[str,Any]:
        """
        Determine whether the current draft is already good enough to stop.

        Uses a concise inline system prompt that asks the LLM to respond with
        ``SUFFICIENT: YES`` when no major improvements are needed, or
        ``SUFFICIENT: NO`` when important issues remain. An optional
        ``REASON:`` line is parsed from the response.

        Only called when ``max_iterations > 1``; when the assessment returns
        ``sufficient=True`` the ``run`` loop breaks early.

        The draft is truncated to 500 characters in the prompt to keep the
        context concise.

        Args:
            query (str): The original user question.
            draft_text (str): The current draft answer (truncated to 500 chars
                in the prompt).
            critique_text (str): The critique generated in the current cycle.

        Returns:
            Dict[str, Any]:
                - 'sufficient' (bool): True if the critique indicates no major
                  improvements are needed.
                - 'reason' (str): Short justification extracted from the
                  ``REASON:`` line, or empty string if not present.
                - 'tokens' (int): Total tokens consumed by this LLM call.
                - 'latency_ms' (int): Latency of the LLM call in milliseconds.
        """

        system_prompt=f""""
            You are a quality evaluator.

            Determine if the critique suggests:
            - NO major improvements needed -> YES
            - OR important issues exist -> NO

            Respond EXACTLY:

            SUFFICIENT: YES or NO
            REASON: <short reason> 
        """

        prompt=f"""
         Question: {query}

         Draft:
         {draft_text[:500]}{"..." if len(draft_text) > 500 else ""}

         Critique:
         {critique_text}    
        """

        response=self.llm.generate(prompt,system_prompt)

        text=response["response"].upper()

        sufficient="SUFFICIENT: YES" in text

        reason=""
        if "REASON:" in response["response"]:
            reason = response["response"].split("REASON:")[-1].strip().split("\n")[0]

        return{
            "sufficient":sufficient,
            "reason":reason,
            "tokens":response["total_tokens"],
            "total_cost":response["total_cost"],
            "latency_ms":response["latency_ms"]
        } 
    

    def run(
        self,
        query:str,
        initial_answer:str=None,
        verbose:bool= True) -> Dict[str,Any]:
        """
        Execute the full reflection loop and return the refined final answer.

        Flow:
        1. If *initial_answer* is provided it is used as the starting draft;
           otherwise ``draft()`` is called to generate one.
        2. For each iteration up to ``max_iterations``:
           a. ``critique()`` evaluates the current answer.
           b. If ``max_iterations > 1``, ``assess_critique()`` checks whether
              the answer is already sufficient — if so the loop ends early.
           c. ``revise()`` incorporates the critique into an improved answer.
        3. Returns the final answer together with run metadata.

        Verbose mode prints a formatted trace to stdout showing the initial
        draft, each critique, and each revised answer.

        Args:
            query (str): The user's research question.
            initial_answer (str, optional): A pre-existing answer to refine
                (e.g. output from a ReAct agent). If None, a draft is generated
                internally. Default is None.
            verbose (bool): If True, prints the draft, critiques, and revised
                answers to stdout. Default is True.

        Returns:
            Dict[str, Any]:
                - 'query' (str): The original user question.
                - 'final_answer' (str): The best answer after all iterations.
                - 'iterations' (int): Number of completed Critique→Revise cycles.
                - 'total_tokens' (int): Cumulative token count across all LLM
                  calls (draft + critiques + assessments + revisions).
                - 'total_time_ms' (int): Wall-clock time for the full run in
                  milliseconds.
        """

        start_time=time.time()
        total_tokens=0
        total_cost=0
        iterations=[]

        if initial_answer:
            current=initial_answer
        
        else:
            draft_result=self.draft(query)
            current=draft_result["draft"]
            total_tokens+=draft_result["tokens"]
        
        if verbose:
            print("="*80)
            print("REFLECTION AGENT STARTING...........")
            print("="*80)
            print("\n" + "=" * 80)
            print("INITIAL ANSWER")
            print("=" * 80)
            print(current)
        

        for i in range(self.max_iterations):
            
            ## Critique process
            critique_result=self.critique(query=query,draft_text=current)
            total_tokens+=critique_result["tokens"]
            total_cost+=critique_result["total_cost"]

            if verbose:
                print("\n" + "-" * 80)
                print(f"CRITIQUE {i+1}")
                print("-" * 80)
                print(critique_result["critique"])

            ## Assess quality 
            if self.max_iterations>1:
                assesment=self.assess_critique(query=query,draft_text=current,critique_text=critique_result["critique"])
                total_tokens+=assesment["tokens"]

                if assesment["sufficient"]:
                    if verbose:
                        print(f"\n✓ Stopping early: {assesment['reason']}")
                    
                    break
                    
            ## Reverse process
            revise_result=self.revise(query=query,draft_text=current,critique_text=critique_result["critique"])
            total_tokens+=revise_result["tokens"]
            total_cost+=revise_result["total_cost"]

            current=revise_result["revised"]

            if verbose:
                print("\n" + "-" * 80)
                print(f"REVISED {i+1}")
                print("-" * 80)
                print(current)
            
            iterations.append({
                "iteration":i+1,
                "critique":critique_result["critique"],
                "revised":current
            })
        
        total_time=int((time.time()-start_time)*1000)

        if verbose:
            print(f"\n{'=' * 80}")
            print("SUMMARY")
            print("="*80)
            print(f"Iterations:{len(iterations)}")
            print(f"Total tokens:{total_tokens}")
            print(f"Total cost:${total_cost:.5f}")
            print(f"Total time:{total_time}ms")

        return{
            "query":query,
            "final_answer":current,
            "iterations":len(iterations),
            "total_tokens":total_tokens,
            "total_cost":total_cost,
            "total_time_ms":total_time
        }





        


        






