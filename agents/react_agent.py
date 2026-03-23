"""
react_agent.py
==============
Implements the ReAct (Reasoning + Acting) agent loop for the Research AI Assistant.

The agent operates in an iterative Think → Act → Observe cycle until it has
gathered enough information to produce a final answer, or until the maximum
number of iterations is reached.

Cycle overview:
    1. **Think** — the LLM is prompted with the current query and all prior
       observations to decide the next best action (RETRIEVE, SEARCH, or ANSWER).
    2. **Act**   — the chosen tool (internal vector retriever or web search) is
       called with the refined query; its output becomes a new observation.
    3. **Answer** — once the agent selects ANSWER (or exhausts iterations),
       all gathered observations are synthesised into a final response by the
       LLM using the answer system prompt.

Classes:
    ReactAgent: Orchestrates the full ReAct loop.

Dependencies:
    prompts.system_prompts (_THINK_SYSTEM_PROMPT, _ANSWER_SYSTEM_PROMPT),
    an LLM client with a ``generate(prompt, system_prompt)`` method,
    a retriever with a ``retrieve(query, max_k)`` method,
    a web-search client with ``_search`` and ``_format_results`` methods.
"""

##============================
## Import Required lIbraries
##============================
import time
import re
from typing import Dict,List,Optional,Any

##============================
## User define python modules
##============================
from prompts.system_prompts import _THINK_SYSTEM_PROMPT,_ANSWER_SYSTEM_PROMPT

class ReactAgent:
    """
    ReAct (Reasoning + Acting) agent that answers research queries by
    iteratively reasoning, selecting a tool, observing the result, and
    repeating until it is ready to produce a final answer.

    The agent supports three actions:
    - **RETRIEVE** : query the internal Qdrant vector knowledge base.
    - **SEARCH**   : query the external web search tool.
    - **ANSWER**   : stop the loop and generate the final response.

    Attributes:
        llm: LLM client exposing a ``generate(prompt, system_prompt) -> dict``
            method that returns ``response``, ``total_tokens``, and ``latency_ms``.
        retriever: Vector-store retriever exposing a
            ``retrieve(query, max_k) -> List[Dict]`` method.
        web_search: Web-search client exposing ``_search(query, max_results)``
            and ``_format_results(results)`` methods.
        max_iteration (int): Maximum number of Think→Act cycles before the
            agent is forced to generate a final answer.
    """

    def __init__(self,llm,retriever,web_search,max_iteration):
        """
        Initialise the ReactAgent with its dependencies and loop limit.

        Args:
            llm: LLM client with a ``generate(prompt, system_prompt)`` method.
            retriever: Retrieval client with a ``retrieve(query, max_k)`` method.
            web_search: Web-search client with ``_search`` and
                ``_format_results`` methods.
            max_iteration (int): Hard cap on the number of Think→Act iterations
                before the agent proceeds directly to answer generation.
        """
        self.llm=llm
        self.retriever=retriever
        self.web_search=web_search
        self.max_iteration=max_iteration
    
    
    def think(self,query:str,observations:List[str]) -> Dict[str,Any]:
        """
        Invoke the LLM to decide the next best action given the current state.

        Builds a prompt that includes the original user query and all prior
        observations, then calls the LLM with ``_THINK_SYSTEM_PROMPT``.
        Parses the structured ``THOUGHT / ACTION / QUERY`` response using regex.

        If the LLM returns an unrecognised action, it defaults to ``ANSWER``
        to avoid an infinite loop.

        Args:
            query (str): The original user question.
            observations (List[str]): Accumulated observations from previous
                Act steps. Pass an empty list on the first iteration.

        Returns:
            Dict[str, Any]: Parsed decision containing:
                - 'thought' (str): The agent's reasoning text.
                - 'action' (str): One of ``'RETRIEVE'``, ``'SEARCH'``, ``'ANSWER'``.
                - 'query' (str): Refined query to pass to the selected tool,
                  or the original query when action is ``'ANSWER'``.
                - 'tokens' (int): Total tokens consumed by this LLM call.
                - 'latency_ms' (int): Latency of the LLM call in milliseconds.
        """
        obs_text="\n".join([f"- {obs}" for obs in observations]) if observations else "None yet"

        prompt=f"""
          User Question: {query}

          Previous Observations:
            {obs_text}

          What should you do next?
        """.strip()

        response=self.llm.generate(user_prompt=prompt, system_prompt=_THINK_SYSTEM_PROMPT.strip())
        text=response["response"]

        thought_match = re.search(r"THOUGHT:(.+?)(?=ACTION:|$)", text, re.DOTALL | re.IGNORECASE)
        action_match = re.search(r"ACTION:\s*(\w+)", text,re.IGNORECASE)
        query_match = re.search(r"QUERY:(.+)", text,re.IGNORECASE)

        thought = thought_match.group(1).strip() if thought_match else ""
        action = action_match.group(1).strip().upper() if action_match else "ANSWER"
        action_query = query_match.group(1).strip() if query_match else query

        ## for safety
        if action not in ["RETRIEVE","SEARCH","ANSWER"]:
            action="ANSWER"

        return{
            "thought":thought,
            "action":action,
            "query":action_query,
            "tokens":response["total_tokens"],
            "total_cost":response["total_cost"],
            "latency_ms":response["latency_ms"]
        }

    def act(self,action:str,query:str) -> Dict[str,Any]:
        """
        Execute the action chosen by ``think`` and return an observation.

        Dispatches to the appropriate tool based on *action*:

        - ``'RETRIEVE'``: Calls ``self.retriever.retrieve(query, max_k=4)``.
          Formats up to 4 chunks (source, title, authors, first 200 chars of text)
          into a human-readable observation string. Returns a fallback message
          if no chunks are found.
        - ``'SEARCH'``: Calls ``self.web_search._search(query, max_results=5)``
          and formats the results via ``self.web_search._format_results``.
        - ``'ANSWER'`` (or any other value): Returns a sentinel observation
          signalling that the loop should proceed to final answer generation.

        Args:
            action (str): The action token — ``'RETRIEVE'``, ``'SEARCH'``,
                or ``'ANSWER'``.
            query (str): The refined query string produced by ``think``.

        Returns:
            Dict[str, Any]: Result dict containing:
                - 'observation' (str): Human-readable summary of tool output.
                - 'sources' (List[str]): List of source identifiers (file names
                  for RETRIEVE, URLs for SEARCH, empty list for ANSWER).
                - 'action_type' (str): Lowercase action label
                  (``'retrieve'``, ``'search'``, or ``'answer'``).
        """

        if action=="RETRIEVE":
            chunks=self.retriever.retrieve(query, max_k=4)
            if chunks:
                observations=f"Internal Knowledge retrieved ({len(chunks)}) sources:\n"
                for chunk in chunks:
                    observations+=f"- [{chunk['source']}, Title:{chunk.get('title','?')}, Authors:{chunk.get('authors','?')}, {chunk['text'][:200]}...\n"
                
            else:
                observations="NO relevent information found in internal knowledge"
            

            return{
                "observation":observations,
                "sources": [f"{c['source']} (Title: {c.get('title','?')})" for c in chunks],
                "action_type":"retrieve"
            }
            
        elif action=="SEARCH":
            search_results=self.web_search._search(query,max_results=5)
            formatted_result=self.web_search._format_results(search_results)

            return{
                "observation":f"Web search completed:\n{formatted_result}",
                "sources":[r["url"] for r in search_results.get("results",[])],
                "actions_type":"search"
            }
            
        else:
            return{
                "observation":"ready to provide the final answer",
                "sources":[],
                "action_type":"answer"
            }
        
    def answer(self,query:str,observations:List[str]) -> Dict[str,Any]:
        """
        Synthesise all gathered observations into a final answer using the LLM.

        Builds a prompt that presents every observation (numbered) alongside
        the original user question, then calls the LLM with
        ``_ANSWER_SYSTEM_PROMPT`` to generate a grounded, citation-aware response.

        Args:
            query (str): The original user question.
            observations (List[str]): All observations accumulated during the
                Think→Act loop. May be empty if no actions were taken.

        Returns:
            Dict[str, Any]: Answer result containing:
                - 'answer' (str): The final natural-language response.
                - 'tokens' (int): Total tokens consumed by this LLM call.
                - 'latency_ms' (int): Latency of the LLM call in milliseconds.
        """

        obs_text="\n\n".join([f"Observation {i+1}:\n{obs}" for i, obs in enumerate(observations)])

        prompt=f"""
        User Question: {query}

        Information Gathered:
           {obs_text}
        
         Provide the comprehensive final answer
        """.strip()

        response=self.llm.generate(prompt,_ANSWER_SYSTEM_PROMPT.strip())

        return{
            "answer":response["response"],
            "tokens":response["total_tokens"],
            "total_cost":response["total_cost"],
            "latency_ms":response["latency_ms"]
        }
    
    def run(self,query:str,verbose:bool=True) -> Dict[str,Any]:
        """
        Execute the full ReAct loop for a user query and return the final result.

        Orchestrates the Think → Act → Observe cycle up to ``max_iteration``
        times. The loop breaks early when the agent selects ``'ANSWER'``.
        After the loop, ``answer()`` is called with all accumulated observations
        to produce the final response.

        Verbose mode prints a structured trace to stdout at each step:
        iteration header, thought, action, query, and a truncated observation
        (≤ 500 chars), followed by a summary of token usage and elapsed time.

        Args:
            query (str): The natural-language question from the user.
            verbose (bool): If True, prints a detailed step-by-step trace to
                stdout. Default is True.

        Returns:
            Dict[str, Any]: Final result dict containing:
                - 'query' (str): The original user question.
                - 'steps' (List[Dict]): Per-iteration records with keys
                  ``iteration``, ``thought``, and ``action``.
                - 'obeservations' (List[str]): All raw observations collected
                  during the loop.
                - 'answer' (str): The synthesised final answer.
                - 'sources' (List[str]): Deduplicated list of all sources
                  referenced across RETRIEVE and SEARCH steps.
                - 'total_tokens' (int): Cumulative token count across all
                  LLM calls (think + answer).
                - 'total_time_ms' (int): Wall-clock time for the full run
                  in milliseconds.
        """

        start_time=time.time()
        observations=[]
        all_sources=[]
        total_tokens=0
        total_cost=0
        steps=[]

        if verbose:
            print("="*80)
            print("REACT AGENT STARTING........")
            print("="*80)
            print(f"Query: {query}\n")
        
        for iteration in range(self.max_iteration):
            if verbose:
                print(f"\n{'-' * 80}")
                print(f"ITERATION {iteration+1}")
                print(f"{'-' * 80}")
            

            ## Think Process
            think_result=self.think(query=query,observations=observations)
            total_tokens+=think_result["tokens"]
            total_cost+=think_result["total_cost"]

            if verbose:
                print(f"\n💭 THOUGHT: {think_result['thought']}")
                print(f"🎯 ACTION: {think_result['action']}")

                if think_result['action']!="ANSWER":
                    print(f"🔍 QUERY: {think_result['query']}")
                
            
            steps.append({
                "iteration":iteration+1,
                "thought":think_result["thought"],
                "action":think_result["action"]
            })

            ## Action process
            if think_result["action"]=="ANSWER":
                break

            act_result=self.act(action=think_result["action"],query=think_result["query"])
            observations.append(act_result["observation"])
            all_sources.extend(act_result["sources"])

            if verbose:
                print(f"\n👁️ OBSERVATION:")
                print(act_result["observation"][:500]+"....." if len(act_result["observation"]) > 500 else act_result["observation"])
        

        ## Final answer process
        if verbose:
            print(f"\n{'=' * 80}")
            print("GENERATING FINAL ANSWER")
            print("=" * 80)
            
        answer_result=self.answer(query=query,observations=observations)
        total_tokens+=answer_result["tokens"]
        total_cost+=answer_result["total_cost"]

        if verbose:
            print(f"\n✅ ANSWER:\n{answer_result['answer']}")
            
        end_time=time.time()
        total_time_ms=int((end_time-start_time)*1000)

        if verbose:
            print(f"\n{'=' * 80}")
            print("SUMMARY")
            print("="*80)
            print(f"Iterations:{len(steps)}")
            print(f"Total tokens:{total_tokens}")
            print(f"Total cost:${total_cost:.5f}")
            print(f"Total time:{total_time_ms}ms")
            print(f"Sources:{len(set(all_sources))}")
        

        return{
            "query":query,
            "steps":steps,
            "obeservations":observations,
            "answer":answer_result["answer"],
            "sources":list(set(all_sources)),
            "total_tokens":total_tokens,
            "total_cost":total_cost,
            "total_time_ms":total_time_ms
        }






































