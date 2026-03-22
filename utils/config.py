"""
config.py
---------
Configuration and utility helpers for the Research Agent.

Responsibilities:
  - Locate and load YAML configuration files (params.yaml + models.yaml).
  - Resolve the active LLM provider, model tier, and embedding tier from
    those files and flatten the values into a single config dict.
  - Validate that all required API keys are present in the environment.
  - Provide a token-counting utility backed by tiktoken.
  - Expose a thin ``get_api_key`` helper and a singleton ``get_config``
    accessor so the rest of the codebase never needs to handle files directly.

Usage:
    from utils.config import get_config, get_api_key, TokenCounter

    cfg = get_config()           # loads config/ directory by default
    key = get_api_key("openai")  # fetches OPENAI_API_KEY from the environment
    tc  = TokenCounter()         # defaults to gpt-4o-mini tokenizer
"""

##================================
## Import Required Libraries
##================================
import os
import yaml
from pathlib import Path
from typing import Dict, Any, List, Optional
from dotenv import load_dotenv
import tiktoken

## Load environment variables from .env file
load_dotenv()


def _find_config_file(filename: str) -> Path:
    """
    Search for a configuration file by walking up the directory tree.

    Starts from the current working directory and ascends up to five levels
    until the file is found.

    Args:
        filename (str): Relative file path to search for (e.g. "config/params.yaml").

    Returns:
        Path: Absolute path to the located file.

    Raises:
        FileNotFoundError: If the file cannot be found within five parent directories.
    """
    for base in [Path.cwd(), Path.cwd().parent]:
        p = base /filename
        if p.exists():
            return p.resolve()
        
    current= Path.cwd()

    for _ in range(5):
        p= current / filename
        if p.exists():
            return p.resolve()

        current = current.parent
        if current == current.parent:
            break

    raise FileNotFoundError(
        f"Could not find '{filename}' in cwd or any of its parent directories.\n"
        f"Searched from: {Path.cwd()}"
    )


class ConfigManager:
    """
    Loads and manages runtime configuration for the Research Agent.

    Reads ``config/params.yaml`` (runtime parameters) and
    ``config/models.yaml`` (model name registry), merges them into a single
    flat config dict, and validates that all required API keys are present
    in the environment.

    Attributes:
        config_dir (Optional[Path]): Directory containing the YAML config files.
        config_path (Optional[Path]): Path to a single config file (fallback mode).
        _config (Dict[str, Any]): Merged runtime configuration dictionary.
        _models (Dict[str, Any]): Model registry loaded from models.yaml.
    """

    def __init__(self, config_path: str = "config"):
        """
        Initialize the ConfigManager.

        Detects whether ``config_path`` points to the default config directory
        or a custom file, loads accordingly, then validates environment variables.

        Args:
            config_path (str): Path to the config directory (default: ``"config"``)
                or an explicit path to a single YAML file.
        """
        self.config_dir: Optional[Path] = None
        self.config_path: Optional[Path] = None
        self._config: Dict[str, Any] = {}
        self._models: Dict[str, Any] = {}

        if config_path.strip("/") == "config":
            self._load_config_dir()
        else:
            self.config_path = self._resolve_config_path(config_path)
            self._load_single_file()
        self._validate_env()

    def _resolve_config_path(self, config_path: str) -> Path:
        """
        Resolve a config file path to an absolute ``Path``.

        Accepts either an absolute path (returned as-is if it exists) or a
        relative path that is located by walking up the directory tree.

        Args:
            config_path (str): Absolute or relative path to the config file.

        Returns:
            Path: Resolved absolute path.

        Raises:
            FileNotFoundError: If the file cannot be found.
        """
        path = Path(config_path)
        if path.is_absolute() and path.exists():
            return path
        return _find_config_file(config_path)

    def _load_config_dir(self) -> None:
        """
        Load ``config/params.yaml`` and ``config/models.yaml``.

        Merges model names, LLM parameters, chunking settings, retrieval
        settings, and data paths from both files into ``self._config``.
        Falls back to a single ``config.yaml`` file if the directory layout
        is not found.

        Raises:
            FileNotFoundError: If neither ``config/params.yaml`` nor
                ``config.yaml`` can be located.
        """
        ## Locate params.yaml — _find_config_file raises if not found
       
        params_file = _find_config_file("config/params.yaml")
       
        ## Fallback to a single root-level config.yaml
        if not params_file:
            single = _find_config_file("config.yaml")
            if single:
                self.config_path = single
                self._load_single_file()
                return
            
            raise FileNotFoundError(
                    "Config not found: config/params.yaml or config.yaml\n"
                    f"Searched from: {Path.cwd()}"
                )

        self.config_dir = params_file.parent

        ## Load params.yaml
        with open(params_file, "r") as f:
            self._config = yaml.safe_load(f) or {}

        ## Load models.yaml (optional — no error if absent)
        models_file = self.config_dir / "models.yaml"
        if models_file.exists():
            with open(models_file, "r") as f:
                self._models = yaml.safe_load(f) or {}

        ## Resolve active provider and tiers
        provider = (self._config.get("provider") or {}).get("default", "openrouter")
        tier = (self._config.get("provider") or {}).get("tier", "general")
        embed_tier = (self._config.get("embedding") or {}).get("tier", "default")

        ## Resolve chat model name and store at top level
        chat_model = (
            (self._models.get(provider) or {}).get("chat") or {}
        ).get(tier)

        if chat_model:
            self._config["model"] = chat_model

        ## Ensure the "rag" sub-dict exists before populating it
        self._config.setdefault("rag", {})

        ## Resolve embedding model for OpenAI (direct) provider only
        if provider == "openai":
            embed_model = (
                (self._models.get("openai") or {}).get("embedding") or {}
            ).get(embed_tier)

            if embed_model:
                self._config["rag"]["embedding_model"] = embed_model
        
        ## Embedding batch size
        batch_size=(self._config.get("embedding") or {}).get("batch_size")

        if batch_size:
            self._config["rag"]["embed_batch_size"]=batch_size

        ## Flatten LLM parameters to the top-level config
        llm = self._config.get("llm") or {}

        if "temperature" not in self._config and "temperature" in llm:
            self._config["temperature"] = llm["temperature"]

        if "max_tokens" not in self._config and "max_tokens" in llm:
            self._config["max_tokens"] = llm["max_tokens"]

        ## Flatten chunking parameters into the rag sub-dict
        chunking = self._config.get("chunking") or {}

        if chunking:
            self._config["rag"]["chunk_size"] = chunking.get("chunk_size",800)
            self._config["rag"]["overlap"] = chunking.get("chunk_overlap",150)

        ## Flatten retrieval parameters into the rag sub-dict
        retrieval = self._config.get("retrieval") or {}

        if retrieval:
            self._config["rag"]["top_k"] = retrieval.get("top_k",4)
            self._config["rag"]["similarity_threshold"] = retrieval["similarity_threshold"]

        ## Qdrant Collection name
        collection_name=(self._config.get("qdrant_client") or {}).get(" collection_name","research_agent")
        if collection_name:
            self._config["rag"]["collection_name"]=collection_name


        ## Flatten data paths
        data_paths = self._config.get("paths") or {}
        if data_paths:
            self._config["data_paths"] = {
                "data_dir": data_paths.get("data_dir"),
                "folder1_dir": data_paths.get("folder1_dir"),
                "folder2_dir": data_paths.get("folder2_dir"),
                "folder3_dir": data_paths.get("folder3_dir"),
            }
            self._config["rag"]["chunk_dir"] = data_paths.get("chunk_dir")
        
        

    def _load_single_file(self) -> None:
        """
        Load configuration from a single YAML file (fallback path).

        Raises:
            FileNotFoundError: If ``self.config_path`` is unset or does not exist.
        """
        if not self.config_path or not self.config_path.exists():
            raise FileNotFoundError(
                f"Config file not found: {self.config_path}\n"
                f"Searched from: {Path.cwd()}"
            )
        with open(self.config_path, "r") as f:
            self._config = yaml.safe_load(f) or {}

    def _load_config(self) -> None:
        """
        Dispatch config loading to the appropriate loader.

        Used when the config path was supplied explicitly rather than
        defaulting to the ``config/`` directory.
        """
        if self.config_dir is not None:
            return
        if self.config_path and self.config_path.exists():
            self._load_single_file()

    def _validate_env(self) -> None:
        """
        Validate that all required API keys are present in the environment.

        Checks the provider-specific key (OpenRouter, OpenAI, Google, or
        Anthropic) plus the mandatory Tavily and Qdrant keys.

        Raises:
            ValueError: If any required API key is missing from the environment.
        """
        provider_cfg = self._config.get("provider") or {}
        provider = provider_cfg.get("default", "")

        if provider == "openrouter":
            if not os.getenv("OPENROUTER_API_KEY"):
                raise ValueError("OPENROUTER_API_KEY is not set in .env file")

        if provider == "openai":
            if not os.getenv("OPENAI_API_KEY"):
                raise ValueError("OPENAI_API_KEY is not set in .env file")

        if provider == "google":
            if not os.getenv("GOOGLE_API_KEY"):
                raise ValueError("GOOGLE_API_KEY is not set in .env file")

        if provider == "anthropic":
            if not os.getenv("ANTHROPIC_API_KEY"):
                raise ValueError("ANTHROPIC_API_KEY is not set in .env file")

        if not os.getenv("TAVILY_API_KEY"):
            raise ValueError("TAVILY_API_KEY is not set in .env file")

        if not os.getenv("QDRANT_API_KEY"):
            raise ValueError("QDRANT_API_KEY is not set in .env file")

        print("All environment variables are set.")

    def dump(self) -> Dict[str, Any]:
        """
        Return a shallow copy of the merged configuration dictionary.

        Returns:
            Dict[str, Any]: Copy of the current configuration state.
        """
        return self._config.copy()


class TokenCounter:
    """
    Token counting utility backed by the ``tiktoken`` library.

    Selects the appropriate BPE encoding for the requested model and
    provides methods to count tokens in plain text or in a list of
    chat-style message dicts.
    """

    def __init__(self, model: str = "gpt-4o-mini"):
        """
        Initialize the TokenCounter with the encoding for the given model.

        Falls back to the ``cl100k_base`` encoding if the model-specific
        encoding cannot be loaded.

        Args:
            model (str): Model name used to select the tokenizer
                (default: ``"gpt-4o-mini"``).
        """
        try:
            ## Select appropriate encoding for the model family
            if "gpt-4" in model.lower():
                self.encoding = tiktoken.encoding_for_model("gpt-4")
            elif "gpt-3.5" in model.lower():
                self.encoding = tiktoken.encoding_for_model("gpt-3.5-turbo")
            else:
                self.encoding = tiktoken.get_encoding("cl100k_base")
        except Exception as e:
            print(f"Error loading tokenizer for '{model}': {e}. Falling back to cl100k_base.")
            self.encoding = tiktoken.get_encoding("cl100k_base")

    def count_tokens(self, text: str) -> int:
        """
        Count the number of tokens in a plain-text string.

        Args:
            text (str): Input text to tokenize.

        Returns:
            int: Number of tokens in ``text``.
        """
        return len(self.encoding.encode(text))

    def count_tokens_in_messages(self, messages: List[Dict[str, Any]]) -> int:
        """
        Count the total number of tokens across a list of chat messages.

        Adds 2 tokens of overhead to account for reply-priming tokens
        inserted by the OpenAI chat format.

        Args:
            messages (List[Dict[str, Any]]): List of message dicts, each
                expected to have ``"role"`` and ``"content"`` keys.

        Returns:
            int: Total token count including per-message overhead.
        """
        token_count = 0
        for message in messages:
            token_count += self.count_tokens(message.get("role", ""))
            token_count += self.count_tokens(message.get("content", ""))

        token_count += 2  ## Overhead for reply priming
        return token_count


def get_api_key(service: str) -> str:
    """
    Retrieve an API key for the specified service from environment variables.

    Args:
        service (str): Service name — one of ``"openrouter"``, ``"openai"``,
            ``"google"``, ``"anthropic"``, ``"tavily"``, ``"qdrant"``.

    Returns:
        str: The API key value.

    Raises:
        ValueError: If ``service`` is unrecognised or the key is not set.
    """
    key_map = {
        "openrouter": "OPENROUTER_API_KEY",
        "openai": "OPENAI_API_KEY",
        "google": "GEMINI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "tavily": "TAVILY_API_KEY",
        "qdrant": "QDRANT_API_KEY",
    }

    env_var = key_map.get(service.lower())

    if not env_var:
        raise ValueError(f"Unknown service: '{service}'. Valid options: {list(key_map)}")

    api_key = os.getenv(env_var)

    if not api_key:
        raise ValueError(
            f"API key not found for service '{service}': set {env_var} in .env"
        )

    return api_key


## Module-level singleton — shared across all callers
_config_instance: Optional[ConfigManager] = None


def get_config(config_path: str = "config") -> ConfigManager:
    """
    Return the global ``ConfigManager`` singleton, creating it on first call.

    Subsequent calls with any argument return the already-initialised instance
    without reloading files.

    Args:
        config_path (str): Path to the config directory or file
            (only used on the first call; default: ``"config"``).

    Returns:
        ConfigManager: The shared configuration manager instance.
    """
    global _config_instance

    if _config_instance is None:
        _config_instance = ConfigManager(config_path)

    return _config_instance
