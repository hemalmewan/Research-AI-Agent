"""
web_search.py
=============
Provides a Tavily-powered web search tool for the Research AI Assistant.

Responsibilities:
- Wraps the Tavily search API with configurable depth, domain preferences,
  and result freshness settings.
- Post-processes raw Tavily results by applying scoring boosts for domain
  authority, content freshness, content length, and query relevance, then
  filters out low-quality or spammy URLs.
- Formats scored results into a human-readable string suitable for direct
  insertion into an LLM prompt.
- Exposes an OpenAI-compatible tool definition (get_tool_definition) so the
  tool can be passed to any LLM tool-calling API.
- Registers the tool in the global ToolRegistry (register_web_search_tool)
  and maintains a module-level singleton (get_web_search_tool).

Dependencies:
    tavily-python, utils.config (get_api_key, get_config),
    utils.llm_services (global_tool_resgistry)
"""

##===========================
## Import Required Libraries
##===========================
import time
from datetime import datetime,timedelta
from typing import Dict,Any,Optional,List
from zoneinfo import ZoneInfo
from tavily import TavilyClient

##===================================
## Import user define python modules
##===================================
from utils.config import get_api_key,get_config
from utils.llm_services import global_tool_resgistry

class WebSearchTool:
    """
    Web search tool backed by the Tavily search API.

    Performs real-time web searches, re-scores results based on domain
    authority, freshness, content quality, and query relevance, and
    formats them for consumption by an LLM pipeline.

    Attributes:
        _config (Dict): Full application configuration dict.
        tavily_client (TavilyClient): Authenticated Tavily API client.
        max_result (int): Maximum number of results to return per search.
        prefer_domains (List[str]): Domain substrings that receive a score boost.
        freshness_days (int): Results published within this many days are boosted;
            older results are penalised.
        search_depth (str): Tavily search depth — 'basic' or 'advanced'.
        timezone (ZoneInfo): Timezone used for timestamping and freshness calculations.
    """

    def __init__(
        self,
        max_result:Optional[int]=None,
        prefer_domains:Optional[List[str]]=None,
        freshness_days:Optional[int]=None,
        search_depth:str="advanced"
    ):

        """
        Initialise the WebSearchTool with Tavily client and search configuration.

        All parameters fall back to values from the application config file
        if not explicitly provided.

        Args:
            max_result (Optional[int]): Maximum number of results to return.
                Config key: 'web.max_results'. Default: 5.
            prefer_domains (Optional[List[str]]): Domain substrings that receive
                a +0.2 score boost (e.g. ['arxiv.org', 'ieee']).
                Config key: 'web.prefer_domains'.
            freshness_days (Optional[int]): Results published within this many
                days receive a +0.1 boost; older results receive -0.1.
                Config key: 'web.freshness_days'. Default: 120.
            search_depth (str): Tavily search depth — 'basic' or 'advanced'.
                Config key: 'web.search_depth'. Default: 'advanced'.
        """

        self._config=get_config()

        ## Initilize Tavily Client
        self.tavily_client=TavilyClient(api_key=get_api_key("tavily"))

        ## Tavily Configurations
        self.max_result=max_result or self._config._config.get("web.max_results",5)
        self.prefer_domains=prefer_domains or self._config._config.get("web.prefer_domains",[".com", ".edu","arxiv.org", "springer", "ieee", "acm"])
        self.freshness_days=freshness_days or self._config._config.get("web.freshness_days",120)
        self.search_depth=search_depth or self._config._config.get("web.search_depth","advanced")
        self.timezone = ZoneInfo(self._config._config.get("output.timezone", "Asia/Colombo"))
    
    def _search(
        self,
        query:str,
        max_results:Optional[int]=None,
        include_domains:Optional[List[str]]=None
        ) -> Dict[str,Any]:
        """
        Execute a web search via the Tavily API and return scored results.

        Builds the Tavily search payload, calls the API, passes raw results
        through _process_results for rescoring, and measures wall-clock latency.
        Returns a structured error dict on any exception so callers can handle
        failures without raising.

        Args:
            query (str): The natural-language search query.
            max_results (Optional[int]): Override for the maximum number of
                results. Falls back to self.max_result if None.
            include_domains (Optional[List[str]]): If provided, restricts
                Tavily results to these domains (e.g. ['arxiv.org']).

        Returns:
            Dict[str, Any]: On success —
                {
                    'status': 'success',
                    'query': str,
                    'results': List[Dict]  — scored and sorted result dicts,
                    'answer': str          — Tavily's synthesised answer snippet,
                    'result_count': int,
                    'latency_ms': int,
                    'checked_at': str      — ISO-like timestamp in configured timezone,
                }
            On failure —
                {
                    'status': 'error',
                    'query': str,
                    'error': str,
                    'results': [],
                    'latency_ms': int,
                }
        """

        start_time=time.time()
        ## Web serach parameters
        search_parameters={
            "query":query,
            "max_results":max_results or self.max_result,
            "search_depth":self.search_depth,
            "include_answer": True,
            "include_raw_content": False
        }

        if include_domains:
            search_parameters["include_domains"]=include_domains
        
        try:
            ## Tavily Search 
            response=self.tavily_client.search(**search_parameters)

            results=self._process_results(query,response)

            latency_ms=int((time.time()-start_time)*1000)

            return {
                "status": "success",
                "query": query,
                "results": results,
                "answer": response.get("answer", ""),
                "result_count": len(results),
                "latency_ms": latency_ms,
                "checked_at": datetime.now(self.timezone).strftime("%Y-%m-%d %H:%M:%S %Z")
            }
        
        except Exception as e:
            latency_ms=int((time.time()-start_time)*1000)

            return {
                "status": "error",
                "query": query,
                "error": str(e),
                "results": [],
                "latency_ms": latency_ms
            }
    
    def _process_results(
        self,
        query:str,
        response:Dict[str,Any]
        ) -> List[Dict[str,Any]]:
        """
        Re-score, filter, and sort raw Tavily results.

        Applies the following cumulative scoring adjustments to each result,
        starting from Tavily's base score (default 0.5):

        +0.20  — URL matches a preferred domain (self.prefer_domains, first match only)
        +0.15  — URL contains an authority indicator (.edu, arxiv.org, ieee, etc.)
        +0.10  — Article published within self.freshness_days
        -0.10  — Article older than self.freshness_days
        +0.05  — Content length > 200 characters
        -0.05  — Content length < 50 characters
        -0.30  — URL contains a spam/clickbait indicator
        +0.10  — Query text found in title + content (case-insensitive)

        Final scores are clamped to [0.0, 1.0], results are sorted descending
        by score, and only the top self.max_result entries are returned.

        Args:
            query (str): The original search query, used for relevance scoring.
            response (Dict[str, Any]): Raw Tavily API response dict containing
                a 'results' key with a list of result dicts.

        Returns:
            List[Dict[str, Any]]: Sorted list (best first) of up to
                self.max_result dicts, each containing:
                - 'title' (str)
                - 'url' (str)
                - 'content' (str)
                - 'score' (float) — final clamped score rounded to 4 d.p.
                - 'published_date' (str | None)
        """

        results=response.get("results",[])

        if not results:
            return []
        
        scored_results=[]
        now=datetime.now(self.timezone)

        for result in results:
            url=result.get("url","")
            content=result.get("content","")
            title=result.get("title","")
            score=result.get("score",0.5)
            published_date=result.get("published_date")

            ##=====================
            ## Domain Preference
            ##=====================
            for domain in self.prefer_domains:
                if domain in url:
                    score+=0.2
                    break
            
            ##=====================
            ## Authority Boost
            ##=====================
            if any(x in url for x in ["arxiv.org", "springer", "ieee", "acm"]):
                score+=0.15
            
            ##=====================
            ## Freshness Boost
            ##=====================
            if published_date:
                try:
                    pub_date=datetime.fromisoformat(published_date)
                    age_days=(now-pub_date).days

                    if age_days<= self.freshness_days:
                        score+=0.1
                    
                    else:
                        score-=0.1
                
                except Exception:
                    pass ## Ignore bad date formats

            
            ##=======================
            ## Conent Quality
            ##=======================
            if len(content) > 200:
                score+=0.05
            
            elif len(content) < 50:
                score-=0.05
            
            ##======================
            ## Basic Spam Filter
            ##======================
            if any(x in url for x in ["clickbait", "ads", "spam"]):
                score-=0.3
            
            ##=====================
            ## User Query Relevent
            ##====================
            if query.lower() in (title+content).lower():
                score+=0.1
            
            ##===================
            ## Normalize Score
            ##===================
            score=max(0.0,min(score,1.0))

            scored_results.append({
                "title":title,
                "url":url,
                "content":content,
                "score":round(score,4),
                "published_date":published_date

            })
    
        ## sort results
        scored_results.sort(key=lambda x: x["score"],reverse=True)

        return scored_results[:self.max_result]

    def _format_results(
        self,
        search_responses:Dict[str,Any],
        include_urls:bool = True,
        max_chars:int =300
    ) -> str:
        """
        Format a search response dict into a human-readable string for LLM prompts.

        Produces a structured text block with three sections:
        1. [SUMMARY]  — Tavily's synthesised answer snippet (omitted if absent).
        2. [SOURCES]  — Numbered list of results with title, truncated content,
                        confidence label, and optionally the URL.
        3. Footer note reminding the reader to verify critical information.

        Confidence labels are derived from the result score:
            score > 0.8  → HIGH
            score > 0.6  → MEDIUM
            score ≤ 0.6  → LOW

        Args:
            search_responses (Dict[str, Any]): Output dict from _search().
            include_urls (bool): Whether to append the source URL to each
                result block. Default: True.
            max_chars (int): Maximum characters of content shown per result
                before truncation with '…'. Default: 300.

        Returns:
            str: Formatted multi-section string ready for LLM context injection,
                or an error message string if status is 'error' or results are empty.
        """

        ##======================
        ## Error Handling
        ##======================
        if search_responses.get("status")=="error":
            return f"[Web Error]: {search_responses.get('error','Unknown error')}"
        
        results=search_responses.get("results",[])

        if not results:
            return "No reliable web results found."
        
        output=[]

        ##==================
        ## summary section
        ##=================
        summary=search_responses.get("answer")
        if summary:
            output.append(f"[SUMMARY]\n{summary.strip()}")
        
        ##=================
        ## Result Section
        ##=================
        output.append("[SOURCES]")

        for i,r in enumerate(results,1):
            title=r.get("title","No title")
            content=r.get("content","")
            url=r.get("url","")
            score=r.get("score",0)

            ## Trim content
            content=content.strip()
            if len(content) > max_chars:
                content=content[:max_chars]+ "....."

            
            ## confidence level
            if score > 0.8:
                confidence="HIGH"
            
            elif score > 0.6:
                confidence="MEDIUM"
            
            else:
                confidence="LOW"
            
            block=f"{i+1}. {title}\n{content}\n[Confidence: {confidence}]"

            if include_urls:
                block+=f"\n{url}"
            
            output.append(block)
        
        ##==============
        ## Footer
        ##==============
        output.append("\n[Note] Verify critical info from official sources.")

        return "\n\n".join(output)


    def get_tool_definition(self) -> Dict[str, Any]:
        """
        Return the OpenAI-compatible tool definition for the web_search function.

        The returned dict follows the OpenAI function-calling schema and can be
        passed directly to any compatible LLM API (OpenAI, OpenRouter, etc.)
        in the 'tools' parameter of a chat completion request.

        Returns:
            Dict[str, Any]: Tool definition dict with keys:
                - 'type': 'function'
                - 'function':
                    - 'name': 'web_search'
                    - 'description': natural-language description for the model
                    - 'parameters': JSON Schema object with the following properties:
                        - 'query' (str, required): the search query
                        - 'max_results' (int, optional): result count cap, default 5
                        - 'include_domains' (List[str], optional): domain filter list
        """

        return {
            "type": "function",
            "function": {
                "name": "web_search",
                "description": (
                    "Search the web for up-to-date, real-world information. "
                    "Use this tool when the question requires current data, recent events, "
                    "news, or information not available in the internal knowledge base. "
                    "Useful for finding latest research trends, announcements, APIs, tools, "
                    "and external references. Prefers reliable and authoritative sources."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": (
                                "The search query. Should be specific and descriptive "
                                "to retrieve accurate web results."
                            )
                        },
                        "max_results": {
                            "type": "integer",
                            "description": (
                                "Maximum number of results to return (default: 5). "
                                "Increase for broader coverage."
                            ),
                            "default": 5
                        },
                        "include_domains": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": (
                                "Optional list of domains to prioritize or restrict results "
                                "(e.g., ['arxiv.org', 'github.com'])."
                            )
                        }
                    },
                    "required": ["query"]
                }
            }
        }

            
def register_web_search_tool() -> WebSearchTool:
    """
    Instantiate a WebSearchTool and register it in the global ToolRegistry.

    Creates a WebSearchTool instance, wraps its _search and _format_results
    methods in a single callable (web_search_func), and registers that
    callable under the name 'web_search' in the module-level ToolRegistry
    alongside the tool's schema definition.

    The inner web_search_func signature matches what the LLM will call:
        web_search_func(query: str, max_result: int = 5) -> str

    Returns:
        WebSearchTool: The newly created and registered WebSearchTool instance.
    """

    tool=WebSearchTool()
    tool_registry=global_tool_resgistry()

    def web_search_func(query:str,max_result:int = 5) -> str:
        response=tool._search(query=query,max_results=max_result)
        return tool._format_results(response)
    
    tool_registry.register_tool(
        name="web_search",
        func=web_search_func,
        description=tool.get_tool_definition()["function"]["description"],
        parameters=tool.get_tool_definition()["function"]["parameters"]
    )
    
    return tool

## configure global web search registry
_web_search_regitry:Optional[WebSearchTool]=None

def get_web_search_tool() -> WebSearchTool:
    """
    Return the module-level singleton WebSearchTool, creating it if necessary.

    Uses a module-level private variable (_web_search_regitry) to ensure only
    one WebSearchTool instance is created per interpreter session, avoiding
    repeated API key lookups and client initialisation.

    Returns:
        WebSearchTool: The shared global WebSearchTool instance.
    """
    global _web_search_regitry
    if _web_search_regitry is None:
        _web_search_regitry=WebSearchTool()
    
    return _web_search_regitry









        





    




            









    

