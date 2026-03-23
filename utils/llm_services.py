"""
llm_services.py
================
Provides a unified abstraction layer for interacting with multiple LLM providers
(OpenAI, OpenRouter, and a local dummy service).

Responsibilities:
- Defines the `LLMService` base interface that all providers must implement.
- Implements concrete provider classes: `OpenRouterService`, `OpenAIService`,
  and `DummyLocalService`.
- Exposes a `ToolRegistry` for registering and retrieving callable tools that
  can be supplied to LLM tool-calling APIs.
- Provides a factory function `llm_acess_provider` that reads configuration and
  returns the appropriate `LLMService` instance.
- Maintains a module-level singleton `ToolRegistry` via `global_tool_resgistry`.

Dependencies:
    openai, utils.config (TokenCounter, get_config, get_api_key)
"""

##===========================
## Import Required Libraries
##===========================
import time
from typing import Any, Dict, List, Optional,Callable
from openai import OpenAI
from utils.config import TokenCounter, get_config, get_api_key


class LLMService:
    """
    Abstract base class that defines the interface for all LLM provider services.

    All concrete provider implementations must subclass this class and override
    the `generate` method. Direct instantiation of this class is not intended.
    """

    def generate(
        self,
        user_prompt: str,
        system_prompt: str,
        **kwargs: Any
    ) -> Dict[Any,str]:
         """
        Abstract method to generate a response from the LLM.

        Subclasses must override this method to implement provider-specific
        API calls and return a standardised response dictionary.

        Args:
            user_prompt (str): The message from the user role.
            system_prompt (str): The instruction injected as the system role.
            **kwargs (Any): Additional provider-specific parameters.

        Returns:
            Dict[Any, str]: A dictionary containing at minimum the keys
                'response'/'content', 'prompt_tokens', 'completion_tokens',
                'total_tokens', 'latency_ms', and 'model'.

        Raises:
            NotImplementedError: Always, until overridden by a subclass.
        """
         raise NotImplementedError

        


class OpenRouterService(LLMService):

    """
    LLM service implementation that routes requests through the OpenRouter API.

    OpenRouter is a unified gateway that proxies requests to many underlying
    models (GPT-4o, Claude, Mistral, etc.) using an OpenAI-compatible interface.

    Attributes:
        api_key (str): API key fetched from configuration for OpenRouter.
        client (OpenAI): OpenAI client pointed at the OpenRouter base URL.
        model (str): Model identifier string (e.g. 'openai/gpt-4o-mini').
        temperature (float): Sampling temperature for generation.
        max_tokens (int): Upper bound on tokens in the generated response.
        token_counter (TokenCounter): Utility for tracking token usage.
    """

    def __init__(
        self,
        model: str = "openai/gpt-4o-mini",
        temperature: float = 0.2,
        max_tokens: int = 1000,
        base_url: str = "https://openrouter.ai/api/v1"
    ):

        """
        Initialise the OpenRouter service client.

        Args:
            model (str): Model identifier to use (default: 'openai/gpt-4o-mini').
            temperature (float): Sampling temperature (default: 0.2).
            max_tokens (int): Maximum tokens in the completion (default: 512).
            base_url (str): Base URL of the OpenRouter API
                (default: 'https://openrouter.ai/api/v1').
        """

        self.api_key=get_api_key("openrouter")
        self.client=OpenAI(api_key=self.api_key,base_url=base_url)
        self.model=model
        self.temperature=temperature
        self.max_tokens=max_tokens
        self.token_counter=TokenCounter(model="gpt-4o-mini")
    
    def generate(
        self,
        user_prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs: Any
    ) -> Dict[Any,str]:

        """
        Send a chat completion request to OpenRouter and return the result.

        Builds a messages list from the optional system prompt and the user
        prompt, calls the OpenRouter chat completions endpoint, measures
        wall-clock latency, and returns a standardised response dictionary.

        Args:
            user_prompt (str): The user-role message to send.
            system_prompt (Optional[str]): An optional system-role instruction
                prepended to the conversation. Omitted if None.
            temperature (Optional[float]): Overrides the instance temperature
                for this call only. Falls back to `self.temperature` if None.
            max_tokens (Optional[int]): Overrides the instance max_tokens for
                this call only. Falls back to `self.max_tokens` if None.
            **kwargs (Any): Extra keyword arguments forwarded to the
                `chat.completions.create` call.

        Returns:
            Dict[Any, str]: {
                'response': str         – generated text content,
                'prompt_tokens': int    – tokens consumed by the prompt,
                'completion_tokens': int – tokens in the completion,
                'total_tokens': int     – combined token count,
                'latency_ms': int       – round-trip time in milliseconds,
                'model': str            – model identifier used,
            }
        """
        messages = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        
        messages.append({"role": "user","content": user_prompt})

        start_time= time.time()
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature if temperature is not None else self.temperature,
            max_tokens=max_tokens if max_tokens is not None else self.max_tokens,
            **kwargs
        )

        end_time=time.time()
        latency=int((end_time-start_time)*1000)
        
        llm_response=response.choices[0].message

        ##calculate token cost
        token_cost=(response.usage.prompt_tokens *0.15 + response.usage.completion_tokens * 0.6)/10**6

        return{
            "response":llm_response.content,
            "prompt_tokens":response.usage.prompt_tokens,
            "completion_tokens":response.usage.completion_tokens,
            "total_tokens":response.usage.total_tokens,
            "total_cost": token_cost,
            "latency_ms":latency,
            "model":self.model
        }
    
    def generate_with_tool(
        self,
        user_prompt: str,
        system_prompt: Optional[str]  =None,
        tools: List[Dict[str,Any]]=None,
        **kwargs
         ) -> Dict[Any,str]:

        """
        Send a tool-enabled chat completion request to OpenRouter.

        Similar to `generate`, but also passes a list of tool definitions to the
        model, allowing it to emit structured tool-call responses instead of (or
        alongside) plain text.

        Args:
            user_prompt (str): The user-role message to send.
            system_prompt (Optional[str]): Optional system-role instruction.
            tools (List[Dict[str, Any]]): List of OpenAI-format tool definition
                dicts (type, function name, description, parameters schema).
            **kwargs: Extra keyword arguments forwarded to the API call.

        Returns:
            Dict[Any, str]: {
                'content': str | None           – text content (may be None when
                                                the model only emits tool calls),
                'tool_calls': list | None       – structured tool call objects,
                'prompt_tokens': int,
                'completion_tokens': int,
                'total_tokens': int,
                'latency_ms': int,
                'model': str,
            }
        """
        messages=[]
        if system_prompt:
            messages.append({"role":"system","content":system_prompt})
        
        messages.append({"role":"user","content":user_prompt})

        start_time=time.time()

        response=self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            **kwargs
        )

        end_time=time.time()

        latency=int((end_time-start_time)*1000)

        llm_response=response.choices[0].message

        ##calculate token cost
        token_cost=(response.usage.prompt_tokens *0.15 + response.usage.completion_tokens * 0.6)/10**6

        return{
            "content":llm_response.content,
            "tool_calls":getattr(llm_response,"tool_calls",None),
            "prompt_tokens":response.usage.prompt_tokens,
            "completion_tokens":response.usage.completion_tokens,
            "total_tokens":response.usage.total_tokens,
            "total_cost": token_cost,
            "latency_ms":latency,
            "model":self.model

        }
        

class OpenAIService(LLMService):

    """
    LLM service implementation backed by the official OpenAI API.

    Uses the OpenAI Python SDK to call the chat completions endpoint
    directly, without the OpenRouter proxy layer.

    Attributes:
        api_key (str): API key fetched from configuration for OpenAI.
        client (OpenAI): Authenticated OpenAI client.
        model (str): OpenAI model identifier (e.g. 'gpt-4o-mini').
        temperature (float): Sampling temperature.
        max_tokens (int): Maximum tokens in the completion.
        token_count (TokenCounter): Utility for tracking token usage.
    """

    def __init__(
        self,
        model: str="gpt-4o-mini",
        temperature: float =0.2,
        max_tokens:int =1000
    ):
       
        """
        Initialise the OpenAI service client.

        Args:
            model (str): OpenAI model identifier (default: 'gpt-4o-mini').
            temperature (float): Sampling temperature (default: 0.2).
            max_tokens (int): Maximum tokens in the completion (default: 512).
        """
        self.api_key=get_api_key("openai")
        self.client=OpenAI(api_key=self.api_key)
        self.model=model
        self.temperature=temperature
        self.max_tokens=max_tokens
        self.token_count=TokenCounter(model=self.model)
    
    def generate(
        self,
        user_prompt: str,
        system_prompt: Optional[str] =None,
        temperature: Optional[float]=None,
        max_tokens: Optional[int]=None,
        **kwargs
    ) -> Dict[Any,str]:
            
        """
        Send a standard chat completion request to the OpenAI API.

        Args:
            user_prompt (str): The user-role message.
            system_prompt (Optional[str]): Optional system-role instruction.
            temperature (Optional[float]): Per-call temperature override.
            max_tokens (Optional[int]): Per-call max_tokens override.
            **kwargs: Extra keyword arguments forwarded to the API call.

        Returns:
            Dict[Any, str]: {
                'content': str,
                'prompt_tokens': int,
                'completion_tokens': int,
                'total_tokens': int,
                'latency_ms': int,
                'model': str,
            }
        """
        messages=[]

        if system_prompt:
            messages.append({"role":"system","content":system_prompt})
        
        messages.append({"role":"user","content":user_prompt})

        start_time=time.time()

        response=self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature= temperature if temperature is not None else self.temperature,
            max_tokens=max_tokens if max_tokens is not None else self.max_tokens,
            **kwargs
        )

        end_time=time.time()
        latency=int((end_time-start_time)*1000)

        llm_response=response.choices[0].message

        ##calculate token cost
        token_cost=(response.usage.prompt_tokens *0.15 + response.usage.completion_tokens * 0.6)/10**6

        return{
            "content":llm_response.content,
            "prompt_tokens":response.usage.prompt_tokens,
            "completion_tokens":response.usage.completion_tokens,
            "total_tokens":response.usage.total_tokens,
            "total_cost": token_cost,
            "latency_ms":latency,
            "model":self.model
        }
    
    def generate_with_tools(
        self,
        user_prompt: str,
        system_prompt: Optional[str] =None,
        tools: List[Dict[str,Any]]= None,
        **kwargs
    ) -> Dict[Any,str]:

        """
        Send a tool-enabled chat completion request to the OpenAI API.

        Passes tool definitions to the model so it can emit structured
        tool-call responses. Mirrors `OpenRouterService.generate_with_tool`.

        Args:
            user_prompt (str): The user-role message.
            system_prompt (Optional[str]): Optional system-role instruction.
            tools (List[Dict[str, Any]]): OpenAI-format tool definition dicts.

        Returns:
            Dict[Any, str]: {
                'content': str | None,
                'tool_calls': list | None,
                'prompt_tokens': int,
                'completion_tokens': int,
                'total_tokens': int,
                'latency_ms': int,
                'model': str,
            }

        Note:
            Bug — `**kwargs` is used in the API call (line 231) but is not
            declared in the method signature, causing a `NameError` at runtime.
        """
        messages=[]

        if system_prompt:
            messages.append({"role":"system","content":system_prompt})
        
        messages.append({"role":"user","content":user_prompt})

        start_time=time.time()
        
        response=self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            **kwargs
        )

        end_time=time.time()
        latency=int((end_time-start_time)*1000)

        llm_response=response.choices[0].message

        ##calculate token cost
        token_cost=(response.usage.prompt_tokens *0.15 + response.usage.completion_tokens * 0.6)/10**6

        return{
            "content":llm_response.content,
            "tool_calls":getattr(llm_response,"tool_calls",None),
            "prompt_tokens":response.usage.prompt_tokens,
            "completion_tokens":response.usage.completion_tokens,
            "total_tokens":response.usage.total_tokens,
            "total_cost": token_cost,
            "latency_ms":latency,
            "model":self.model
        }


class DummyLocalService(LLMService):
    """
    A no-op LLM service that returns hardcoded responses for testing.

    Useful for unit tests and local development when no real API key is
    available or when API calls must be avoided to control costs.

    Attributes:
        model (str): Fixed identifier string 'dummy_local'.
    """

    def __init__(self,):

        """
        Initialise the dummy service with a fixed model identifier.
        No API keys or network connections are required.
        """

        self.model="dummy_local"
    
    def generate(
        self, 
        user_prompt: str, 
        system_prompt: Optional[str]= None, 
        **kwargs) -> Dict[Any, str]:

        """
        Return a hardcoded dummy response without making any API call.

        Args:
            user_prompt (str): Accepted but ignored.
            system_prompt (Optional[str]): Accepted but ignored.
            **kwargs: Accepted but ignored.

        Returns:
            Dict[Any, str]: {
                'content': set  – a set containing a single descriptive string,
                'prompt_tokens': 50  (fixed),
                'completion_tokens': 20  (fixed),
                'total_tokens': 70  (fixed),
                'latency_ms': 100  (fixed),
                'model': 'dummy local',
            }
        """
        response_text={
            "This is a dummy model provider created for testing purpose."
        }

        return{
            "content":response_text,
            "prompt_tokens":50,
            "completion_tokens":20,
            "total_tokens":70,
            "latency_ms":100,
            "model":"dummy local"

        }

class ToolRegistry:
 
    """
    A registry that stores callable tools and their OpenAI-format definitions.

    Tools registered here can be retrieved by name for execution and their
    schema definitions can be passed directly to LLM tool-calling APIs.

    Attributes:
        _tool (Dict[str, Callable]): Maps tool name → callable function.
        _tool_definition (List[Dict[str, Any]]): Ordered list of OpenAI-format
            tool definition dicts (type, function name, description, parameters).
    """

    def __init__(self):
    
        """
        Initialise an empty tool registry with no registered tools.
        """

        self._tool:Dict[str,Callable]={}
        self._tool_definition:List[Dict[str,Any]]=[]
    
    def register_tool(
        self,
        name:str,
        func:Callable,
        description:str,
        parameters:Dict[str,Any]
    ) -> None:

        """
        Register a new tool in the registry.

        Stores the callable under `name` and appends an OpenAI-format
        function definition dict to the definitions list.

        Args:
            name (str): Unique identifier for the tool.
            func (Callable): The Python function to invoke when the tool is called.
            description (str): Human-readable description used in the tool schema.
            parameters (Dict[str, Any]): JSON Schema object describing the
                function's parameters (passed directly to the API).

        Returns:
            None
        """
        self._tool[name]=func

        tool_def={
            "type":"function",
            "function":{
                "name":name,
                "description":description,
                "parameters":parameters
            }
        }

        self._tool_definition.append(tool_def)
    
    def get_tool(self,name:str)-> Optional[Callable]:
        """
        Retrieve a registered callable by name.

        Args:
            name (str): The tool name to look up.

        Returns:
            Optional[Callable]: The registered function, or an empty string ''
                if the name is not found (Note: should return None for consistency).
        """

        return self._tool.get(name,"")
    
    def get_tool_definition(self) -> List[Dict[str,Any]]:

        """
        Return a shallow copy of all registered tool definition dicts.

        Returns:
            List[Dict[str, Any]]: A copy of the tool definitions list, safe to
                mutate without affecting the registry's internal state.
        """

        return self._tool_definition.copy()

    def list_tools(self) -> List[str]:

        """
        Return the names of all currently registered tools.

        Returns:
            List[str]: A list of tool name strings in insertion order.
        """

        return list(self._tool.keys())

    def get_tools_header(self) -> str:

        """
        Build a human-readable summary of all registered tools for use in prompts.

        Formats each tool as a bullet point with its name and description,
        suitable for insertion into a system prompt to inform the model of
        available external tools.

        Returns:
            str: A formatted multi-line string listing all tools, or the message
                'No external tools available.' if the registry is empty.

        Note:
            Bug — references `self._tools` and `self._tool_definitions` instead
            of the correct attribute names `self._tool` and `self._tool_definition`,
            causing an `AttributeError` at runtime.
         """

        if not self._tool:
            return "No external tools available."
            
        header = "Available External Tools:\n\n"
        for tool_def in self._tool_definition:
            func_def = tool_def["function"]
            header += f"- {func_def['name']}: {func_def['description']}\n"
            
        header += "\nNote: Internal RAG retrieval is always available but not listed as a tool."
        
        return header
    

def llm_access_provider(config:Optional[Dict[str,Any]]= None) -> LLMService:

    """
    Factory function that reads configuration and returns the appropriate LLMService.

    Inspects the 'provider' key in the resolved configuration to decide which
    concrete `LLMService` subclass to instantiate. Falls back to
    `DummyLocalService` when the model name contains 'dummy'.

    Args:
        config (Optional[Dict[str, Any]]): An optional configuration override
            dict. Currently unused — the function always calls `get_config()`
            regardless of whether `config` is supplied.

    Returns:
        LLMService: An instance of `OpenRouterService`, `OpenAIService`, or
            `DummyLocalService` depending on the resolved configuration.

    Raises:
        ValueError: If the provider is not 'openrouter' or 'openai'.
    """

    if config is None:
        config_doc=get_config()
        model=config_doc._config.get("model","gpt-4o-mini")
        temperature=config_doc._config.get("temperature",0.2)
        max_tokens=config_doc._config.get("max_tokens",1000)
        provider=(config_doc._config.get("provider") or {}).get("default") or config_doc.get("provider.default")
        base_url=(config_doc._config.get("provider") or {}).get("openrouter_base_url") or config_doc.get("provider.openrouter_base_url")
    
    else:
        model=config.get("model","gpt-4o-mini")
        temperature=config.get("temperature",0.2)
        max_tokens=config.get("max_tokens",1000)
        provider=(config.get("provider") or {}).get("default") or config.get("provider.default")
        base_url=(config.get("provider") or {}).get("openrouter_base_url") or config.get("provider.openrouter_base_url")
    
    if "dummy" in model.lower():
        return DummyLocalService()
    
    if provider=="openrouter":
        return OpenRouterService(
            model=model or "openai/gpt-4o-mini",
            temperature=temperature,
            max_tokens=max_tokens,
            base_url=base_url
        )
    
    if provider!="openrouter" or provider!="openai":
        raise ValueError(f"Unknown Provider:{provider}. Please use Openrouter,OpenAI,Gemini or Claude.")
    
    if provider=="openai":
        return OpenAIService(
            model=model or "gpt-4o-mini",
            temperature=temperature,
            max_tokens=max_tokens
        )



## global Tool registry
_tool_registry:Optional[ToolRegistry] = None

def global_tool_resgistry() -> ToolRegistry:
    """
    Return the module-level singleton ToolRegistry, creating it if necessary.

    Implements the singleton pattern using a module-level private variable
    `_tool_registry`. Safe to call multiple times — only one instance is ever
    created per interpreter session.

    Returns:
        ToolRegistry: The shared global tool registry instance.
    """

    global _tool_registry

    if _tool_registry is None:
        _tool_registry= ToolRegistry()
    
    return _tool_registry





        



    

    

        
            

        

