import io
import json
import os
import unittest
from unittest.mock import patch

from brain.ollama import DEFAULT_KEEP_ALIVE, OllamaClient, OllamaError
from brain.provider import HybridBrainClient, OpenAICompatibleClient, get_brain_client


class BrainProviderTests(unittest.TestCase):
    def test_ollama_includes_keep_alive_for_low_ram_unloading(self) -> None:
        response = io.BytesIO(b'{"message":{"role":"assistant","content":"ok"}}')
        with patch("brain.ollama.urlopen", return_value=response) as urlopen_mock:
            OllamaClient().ask("Hello")
        payload = json.loads(urlopen_mock.call_args.args[0].data)
        self.assertEqual(payload["keep_alive"], DEFAULT_KEEP_ALIVE)

    def test_openai_compatible_client_parses_response_and_tool_calls(self) -> None:
        cloud_payload = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_99",
                                "type": "function",
                                "function": {"name": "list_dir", "arguments": '{"path": "/tmp"}'},
                            }
                        ],
                    }
                }
            ]
        }
        client = OpenAICompatibleClient(model="gpt-test", api_key="sk-test")
        with patch(
            "brain.provider.urlopen",
            return_value=io.BytesIO(json.dumps(cloud_payload).encode("utf-8")),
        ):
            res = client.chat([{"role": "user", "content": "list /tmp"}])
        self.assertEqual(len(res.tool_calls), 1)
        self.assertEqual(res.tool_calls[0].name, "list_dir")
        self.assertEqual(res.tool_calls[0].arguments, {"path": "/tmp"})

    def test_hybrid_falls_back_to_cloud_when_local_fails(self) -> None:
        class FailingLocal:
            provider_name = "ollama"

            def ask(self, *args, **kwargs):
                raise OllamaError("down")

            def chat(self, *args, **kwargs):
                raise OllamaError("down")

        class CloudOk:
            provider_name = "cloud"

            def ask(self, *args, **kwargs):
                return "cloud-answer"

            def chat(self, *args, **kwargs):
                return "cloud-chat"

        hybrid = HybridBrainClient(primary=FailingLocal(), fallback=CloudOk())
        self.assertEqual(hybrid.ask("hi"), "cloud-answer")
        self.assertEqual(hybrid.chat([{"role": "user", "content": "hi"}]), "cloud-chat")

    def test_get_brain_client_respects_env(self) -> None:
        with patch.dict(os.environ, {"MYBUD_PROVIDER": "cloud"}):
            self.assertEqual(get_brain_client().provider_name, "cloud")
        with patch.dict(os.environ, {"MYBUD_PROVIDER": "hybrid"}):
            self.assertEqual(get_brain_client().provider_name, "hybrid")
        with patch.dict(os.environ, {"MYBUD_PROVIDER": "ollama"}):
            self.assertEqual(get_brain_client().provider_name, "ollama")


if __name__ == "__main__":
    unittest.main()
