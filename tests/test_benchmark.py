import json
import tempfile
import unittest
from pathlib import Path

from brain.ollama import OllamaResponse, OllamaToolCall
from experiments.benchmark import run_benchmark


class FakeBenchmarkClient:
    def chat(self, messages, tools=None, format_json=False, max_predict=1024) -> OllamaResponse:
        system_msg = messages[0]["content"]
        if "curriculum architect" in system_msg:
            return OllamaResponse(
                content=json.dumps(
                    {
                        "title": "Bench Path",
                        "goal": "Benchmark planning",
                        "rationale": "Test JSON",
                        "steps": [
                            {"title": "Step 1", "objective": "Write probe", "task_prompt": "Write bench-ok"}
                        ],
                    }
                )
            )
        if "strict self-evaluator" in system_msg:
            return OllamaResponse(
                content=json.dumps(
                    {
                        "score": 95,
                        "passed": True,
                        "concept": "Bench verification",
                        "evidence": "Probe written",
                        "assessment": "Good",
                    }
                )
            )
        user_msg = messages[-1]["content"]
        if not any(m["role"] == "tool" for m in messages):
            marker = "Write 'bench-ok' to "
            path = user_msg.split(marker, 1)[1].split(" and finish.", 1)[0]
            return OllamaResponse(
                content="Writing probe.",
                tool_calls=(
                    OllamaToolCall(
                        name="write_file",
                        arguments={"path": path, "content": "bench-ok\n"},
                        call_id="b1",
                    ),
                ),
            )
        return OllamaResponse(content="Done.")


class BenchmarkTests(unittest.TestCase):
    def test_benchmark_runs_and_writes_markdown_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = run_benchmark(
                client=FakeBenchmarkClient(),
                include_live_model=True,
                journal_root=Path(tmp),
            )
            self.assertEqual(report["passed"], 5)
            self.assertEqual(report["total"], 5)
            self.assertEqual(report["pass_rate"], 1.0)
            self.assertTrue(Path(report["report_path"]).is_file())


if __name__ == "__main__":
    unittest.main()
