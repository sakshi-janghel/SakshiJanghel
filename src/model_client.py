"""Small OpenRouter-compatible client with explicit timeout and safe failure."""
import json
from typing import Any

from langchain_core.prompts import ChatPromptTemplate
import requests

from src.config import Settings


class ProviderError(RuntimeError):
    pass


class RateLimited(ProviderError):
    pass


class ModelClient:
    def __init__(self, settings: Settings):
        self.settings = settings

    @property
    def enabled(self) -> bool:
        return self.settings.model_enabled

    def complete_json(self, system_prompt: str, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.enabled:
            raise ProviderError("model provider is not configured")
        messages = self._format_messages(system_prompt, payload)
        try:
            response = requests.post(
                self.settings.openrouter_url,
                headers={"Authorization": f"Bearer {self.settings.openrouter_api_key}",
                         "Content-Type": "application/json", "X-Title": "CloudServe Support Prototype"},
                json={"model": self.settings.model_name, "temperature": 0,
                      "response_format": {"type": "json_object"},
                      "messages": messages},
                timeout=self.settings.request_timeout_seconds,
            )
        except requests.Timeout as exc:
            raise ProviderError("model provider timed out") from exc
        except requests.RequestException as exc:
            raise ProviderError("model provider is unavailable") from exc
        if response.status_code == 429:
            raise RateLimited("model provider rate limit reached")
        if response.status_code >= 500:
            raise ProviderError("model provider returned a server error")
        if response.status_code >= 400:
            raise ProviderError(f"model provider rejected the request ({response.status_code})")
        try:
            content = response.json()["choices"][0]["message"]["content"]
            if isinstance(content, dict):
                return content
            if not isinstance(content, str):
                raise ValueError("response content is not text")
            try:
                parsed = json.loads(content)
            except json.JSONDecodeError:
                start, end = content.find("{"), content.rfind("}")
                if start < 0 or end <= start:
                    raise
                parsed = json.loads(content[start:end + 1])
            if not isinstance(parsed, dict):
                raise ValueError("model response is not an object")
            return parsed
        except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ProviderError("model returned malformed JSON") from exc

    @staticmethod
    def _format_messages(system_prompt: str, payload: dict[str, Any]) -> list[dict[str, str]]:
        prompt = ChatPromptTemplate.from_messages([
            ("system", "{system_prompt}"),
            ("human", "{payload_json}"),
        ])
        formatted = prompt.format_messages(
            system_prompt=system_prompt,
            payload_json=json.dumps(payload, ensure_ascii=False),
        )
        return [
            {"role": "user" if message.type == "human" else message.type, "content": message.content}
            for message in formatted
        ]
