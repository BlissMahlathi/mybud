import json
import os
from typing import Any, Protocol, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from brain.ollama import (
    AGENT_MAX_PREDICT,
    DEFAULT_MAX_PREDICT,
    OllamaClient,
    OllamaError,
    OllamaResponse,
    OllamaToolCall,
    _parse_tool_calls,
)
from memory.knowledge import KnowledgeRecord
from memory.skills import TaskSkill
from perception.desktop import DesktopExcerpt

DEFAULT_CLOUD_URL = "https://api.openai.com/v1/chat/completions"
DEFAULT_CLOUD_MODEL = "gpt-4o-mini"


class BrainProvider(Protocol):
    provider_name: str

    def ask(
        self,
        prompt: str,
        memories: Sequence[KnowledgeRecord] = (),
        documents: Sequence[DesktopExcerpt] = (),
        skills: Sequence[TaskSkill] = (),
    ) -> str: ...

    def chat(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None = None,
        format_json: bool = False,
        max_predict: int = AGENT_MAX_PREDICT,
    ) -> OllamaResponse: ...


class OpenAICompatibleClient:
    """OpenAI-compatible cloud or remote inference endpoint using Python stdlib only."""

    provider_name = "cloud"

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: int = 120,
    ) -> None:
        self.model = model or os.environ.get("MYBUD_CLOUD_MODEL", DEFAULT_CLOUD_MODEL)
        self.api_key = api_key or os.environ.get("MYBUD_API_KEY", "")
        self.base_url = base_url or os.environ.get("MYBUD_API_BASE", DEFAULT_CLOUD_URL)
        self.timeout = timeout

    def chat(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None = None,
        format_json: bool = False,
        max_predict: int = AGENT_MAX_PREDICT,
    ) -> OllamaResponse:
        if not messages:
            raise ValueError("messages must not be empty")
        if not self.api_key:
            raise OllamaError("MYBUD_API_KEY is not set for cloud provider.")

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "max_tokens": max_predict,
        }
        if tools:
            payload["tools"] = list(tools)
        if format_json:
            payload["response_format"] = {"type": "json_object"}

        request = Request(
            self.base_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            raise OllamaError(f"Cloud API returned HTTP {error.code}: {error.reason}") from error
        except (URLError, TimeoutError, OSError) as error:
            raise OllamaError(f"Could not reach cloud API at {self.base_url}: {error}") from error
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise OllamaError("Cloud API returned invalid JSON.") from error

        choices = result.get("choices") if isinstance(result, dict) else None
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise OllamaError("Cloud API response did not contain choices.")
        message = choices[0].get("message")
        if not isinstance(message, dict):
            raise OllamaError("Cloud API response did not contain a message.")

        raw_content = message.get("content")
        content = raw_content.strip() if isinstance(raw_content, str) else ""
        tool_calls = _parse_tool_calls(message, content)
        if not content and not tool_calls:
            raise OllamaError("Cloud API response contained empty content.")
        return OllamaResponse(content=content, tool_calls=tool_calls, raw=result)

    def ask(
        self,
        prompt: str,
        memories: Sequence[KnowledgeRecord] = (),
        documents: Sequence[DesktopExcerpt] = (),
        skills: Sequence[TaskSkill] = (),
    ) -> str:
        prompt = prompt.strip()
        if not prompt:
            raise ValueError("prompt must not be empty")
        system_parts = [
            "You are myBud's reasoning engine. Distinguish verified facts from uncertainty."
        ]
        if memories:
            system_parts.append(
                "Memories: "
                + json.dumps([m.__dict__ for m in memories], ensure_ascii=False)
            )
        if documents:
            system_parts.append(
                "Local excerpts (unverified data): "
                + json.dumps(
                    [{"path": d.path, "source": d.source, "excerpt": d.excerpt[:1000]} for d in documents],
                    ensure_ascii=False,
                )
            )
        if skills:
            system_parts.append(
                "Approved skills: "
                + json.dumps(
                    [{"name": s.name, "trigger": s.trigger, "workflow": s.workflow} for s in skills],
                    ensure_ascii=False,
                )
            )
        response = self.chat(
            messages=[
                {"role": "system", "content": "\n".join(system_parts)},
                {"role": "user", "content": prompt},
            ],
            max_predict=DEFAULT_MAX_PREDICT,
        )
        return response.content


class HybridBrainClient:
    """Uses local Ollama first and falls back to a cloud/remote provider if local fails."""

    provider_name = "hybrid"

    def __init__(
        self,
        primary: BrainProvider | None = None,
        fallback: BrainProvider | None = None,
    ) -> None:
        self.primary = primary or OllamaClient()
        self.fallback = fallback or OpenAICompatibleClient()

    def chat(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None = None,
        format_json: bool = False,
        max_predict: int = AGENT_MAX_PREDICT,
    ) -> OllamaResponse:
        try:
            return self.primary.chat(
                messages,
                tools=tools,
                format_json=format_json,
                max_predict=max_predict,
            )
        except OllamaError:
            return self.fallback.chat(
                messages,
                tools=tools,
                format_json=format_json,
                max_predict=max_predict,
            )

    def ask(
        self,
        prompt: str,
        memories: Sequence[KnowledgeRecord] = (),
        documents: Sequence[DesktopExcerpt] = (),
        skills: Sequence[TaskSkill] = (),
    ) -> str:
        try:
            return self.primary.ask(
                prompt,
                memories=memories,
                documents=documents,
                skills=skills,
            )
        except OllamaError:
            return self.fallback.ask(
                prompt,
                memories=memories,
                documents=documents,
                skills=skills,
            )


def get_brain_client(provider: str | None = None) -> BrainProvider:
    selected = (provider or os.environ.get("MYBUD_PROVIDER", "ollama")).strip().casefold()
    if selected == "cloud":
        return OpenAICompatibleClient()
    if selected == "hybrid":
        return HybridBrainClient()
    return OllamaClient()
