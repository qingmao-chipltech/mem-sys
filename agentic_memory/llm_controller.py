from typing import Dict, Optional, Literal, Any
import os
import json
from abc import ABC, abstractmethod
import requests


def load_llm_config(config_path: Optional[str] = None) -> dict:
    """Load config/llm_config.json, if present."""
    if config_path is None:
        config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                   "config", "llm_config.json")
    if not os.path.exists(config_path):
        return {}
    with open(config_path, "r", encoding="utf-8") as file:
        config = json.load(file)
    if not isinstance(config, dict):
        raise ValueError("LLM config must contain a JSON object")
    return config

class BaseLLMController(ABC):
    @abstractmethod
    def get_completion(self, prompt: str) -> str:
        """Get completion from LLM"""
        pass

    def _generate_empty_value(self, schema_type: str, schema_items: dict = None) -> Any:
        """Generate empty value based on JSON schema type."""
        if schema_type == "array":
            return []
        elif schema_type == "string":
            return ""
        elif schema_type == "object":
            return {}
        elif schema_type == "number" or schema_type == "integer":
            return 0
        elif schema_type == "boolean":
            return False
        return None

    def _generate_empty_response(self, response_format: dict) -> dict:
        """Generate empty response matching the expected schema."""
        if "json_schema" not in response_format:
            return {}

        schema = response_format["json_schema"]["schema"]
        result = {}

        if "properties" in schema:
            for prop_name, prop_schema in schema["properties"].items():
                result[prop_name] = self._generate_empty_value(
                    prop_schema["type"],
                    prop_schema.get("items")
                )

        return result

class OpenAIController(BaseLLMController):
    """Controller for OpenAI and OpenAI-compatible APIs."""
    def __init__(self, model: str = "gpt-4", api_key: Optional[str] = None,
                 base_url: Optional[str] = None, response_format_type: Optional[str] = None):
        if response_format_type not in (None, "json_schema", "json_object"):
            raise ValueError("Provider response_format must be 'json_schema' or 'json_object'.")
        self.response_format_type = response_format_type
        try:
            from openai import OpenAI
            self.model = model
            if api_key is None:
                api_key = os.getenv('OPENAI_API_KEY')
            if api_key is None:
                raise ValueError("OpenAI API key not found. Set OPENAI_API_KEY environment variable.")
            client_kwargs = {"api_key": api_key}
            if base_url:
                client_kwargs["base_url"] = base_url
            self.client = OpenAI(**client_kwargs)
        except ImportError:
            raise ImportError("OpenAI package not found. Sync the project with: uv sync --locked")

    def get_completion(self, prompt: str, response_format: dict, temperature: float = 1.0, max_tokens: int = None) -> str:
        if self.response_format_type == "json_object" and response_format:
            response_format = {"type": "json_object"}
        # Build kwargs dynamically based on model type
        kwargs = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "You must respond with a JSON object."},
                {"role": "user", "content": prompt}
            ],
            "response_format": response_format,
            "temperature": temperature,
        }

        # GPT-5 and newer reasoning models use max_completion_tokens
        if max_tokens is not None:
            if "gpt-5" in self.model.lower() or "o1" in self.model.lower() or "o3" in self.model.lower():
                kwargs["max_completion_tokens"] = max_tokens
            else:
                kwargs["max_tokens"] = max_tokens

        response = self.client.chat.completions.create(**kwargs)
        return response.choices[0].message.content

class OllamaController(BaseLLMController):
    def __init__(self, model: str = "llama2"):
        from ollama import chat
        self.model = model

    def get_completion(self, prompt: str, response_format: dict, temperature: float = 1.0) -> str:
        try:
            from litellm import completion

            response = completion(
                model="ollama_chat/{}".format(self.model),
                messages=[
                    {"role": "system", "content": "You must respond with a JSON object."},
                    {"role": "user", "content": prompt}
                ],
                response_format=response_format,
            )
            return response.choices[0].message.content
        except Exception as e:
            empty_response = self._generate_empty_response(response_format)
            return json.dumps(empty_response)

class SGLangController(BaseLLMController):
    """LLM controller for SGLang server using HTTP requests.

    SGLang provides fast local inference with RadixAttention for efficient KV cache reuse.
    This controller communicates with a SGLang server via HTTP.

    Args:
        model: Model identifier (e.g., "meta-llama/Llama-3.1-8B-Instruct")
        sglang_host: SGLang server host URL (default: "http://localhost")
        sglang_port: SGLang server port (default: 30000)
    """
    def __init__(self, model: str = "llama2", sglang_host: str = "http://localhost", sglang_port: int = 30000):
        self.model = model
        self.sglang_host = sglang_host
        self.sglang_port = sglang_port
        self.base_url = f"{sglang_host}:{sglang_port}"

    def get_completion(self, prompt: str, response_format: dict, temperature: float = 1.0) -> str:
        try:
            json_schema = response_format.get("json_schema", {}).get("schema", {})
            json_schema_str = json.dumps(json_schema)

            payload = {
                "text": prompt,
                "sampling_params": {
                    "temperature": temperature,
                    "max_new_tokens": 1000,
                    "json_schema": json_schema_str
                }
            }

            response = requests.post(
                f"{self.base_url}/generate",
                headers={"Content-Type": "application/json"},
                json=payload,
                timeout=60
            )

            if response.status_code == 200:
                result = response.json()
                generated_text = result.get("text", "")
                return generated_text
            else:
                print(f"SGLang server returned status {response.status_code}: {response.text}")
                raise Exception(f"SGLang server error: {response.status_code}")

        except Exception as e:
            print(f"SGLang completion error: {e}")
            empty_response = self._generate_empty_response(response_format)
            return json.dumps(empty_response)

class OpenRouterController(BaseLLMController):
    """LLM controller for OpenRouter API using litellm.

    OpenRouter provides access to multiple LLM providers through a unified API.
    This controller uses litellm to interface with OpenRouter, supporting any model
    available on the OpenRouter platform.

    Args:
        model: Model identifier (e.g., "openai/gpt-4o-mini", "anthropic/claude-3.5-sonnet").
               The "openrouter/" prefix is automatically added if not present.
        api_key: OpenRouter API key. If None, reads from OPENROUTER_API_KEY env variable.

    Raises:
        ValueError: If API key is not provided and not found in environment.

    Examples:
        >>> controller = OpenRouterController("openai/gpt-4o-mini", api_key="your-key")
        >>> controller = OpenRouterController("google/gemini-2.0-flash-001:free")
    """

    def __init__(self, model: str = "openai/gpt-4o-mini", api_key: Optional[str] = None):
        # For litellm, prepend "openrouter/" if not already present
        if not model.startswith("openrouter/"):
            self.model = f"openrouter/{model}"
        else:
            self.model = model

        if api_key is None:
            api_key = os.getenv('OPENROUTER_API_KEY')
        if api_key is None:
            raise ValueError("OpenRouter API key not found. Set OPENROUTER_API_KEY environment variable.")

        # Set the environment variable for litellm to use
        os.environ['OPENROUTER_API_KEY'] = api_key
        self.api_key = api_key

    def get_completion(self, prompt: str, response_format: dict, temperature: float = 1.0) -> str:
        """Get completion from OpenRouter API.

        Args:
            prompt: The prompt to send to the LLM.
            response_format: JSON schema specifying the expected response format.
            temperature: Sampling temperature (0.0 to 1.0).

        Returns:
            JSON string containing the LLM response.
        """
        try:
            from litellm import completion

            response = completion(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You must respond with a JSON object."},
                    {"role": "user", "content": prompt}
                ],
                response_format=response_format,
                temperature=temperature
            )
            return response.choices[0].message.content
        except Exception as e:
            # Silently fall back to empty response on error
            empty_response = self._generate_empty_response(response_format)
            return json.dumps(empty_response)

class LLMController:
    """LLM-based controller for memory metadata generation.

    Supports multiple backends: OpenAI, Ollama, SGLang, and OpenRouter.
    """
    def __init__(self,
                 backend: Literal["openai", "ollama", "sglang", "openrouter"] = "openai",
                 model: str = "gpt-4",
                 api_key: Optional[str] = None,
                 sglang_host: str = "http://localhost",
                 sglang_port: int = 30000,
                 config_path: Optional[str] = None):
        config = load_llm_config(config_path)
        if config.get("backend") and backend == "openai":
            backend = config["backend"]
        provider = config.get("providers", {}).get(backend, {})
        model = provider.get("model", model)
        api_key = provider.get("api_key", api_key)
        base_url = provider.get("base_url")
        response_format_type = provider.get("response_format")
        if backend == "openai":
            self.llm = OpenAIController(model, api_key, base_url, response_format_type)
        elif backend == "deepseek":
            self.llm = OpenAIController(
                model if model != "gpt-4" else "deepseek-chat",
                api_key or os.getenv("DEEPSEEK_API_KEY"),
                base_url or "https://api.deepseek.com/v1",
                response_format_type)
        elif backend == "ollama":
            self.llm = OllamaController(model)
        elif backend == "sglang":
            self.llm = SGLangController(model, sglang_host, sglang_port)
        elif backend == "openrouter":
            self.llm = OpenRouterController(model, api_key)
        else:
            raise ValueError("Backend must be one of: 'openai', 'deepseek', 'ollama', 'sglang', 'openrouter'")

    def get_completion(self, prompt: str, response_format: dict = None, temperature: float = 1.0) -> str:
        return self.llm.get_completion(prompt, response_format, temperature)

    def check_available(self) -> None:
        """Require a valid structured response without sending any stored notes."""
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "health_check",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {"status": {"type": "string", "enum": ["ok"]}},
                    "required": ["status"],
                    "additionalProperties": False,
                },
            },
        }
        try:
            response = self.llm.get_completion('Return exactly this JSON object: {"status":"ok"}.',
                                               response_format=response_format)
            if json.loads(response) != {"status": "ok"}:
                raise ValueError("Unexpected health check response")
        except Exception as exc:
            # Provider exceptions can contain credentials or raw payloads.
            raise RuntimeError("LLM 验证失败，请检查模型、凭据和服务地址。") from exc
