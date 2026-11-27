import json
import time
from http.client import HTTPConnection, HTTPException

from pydantic import BaseModel, ValidationError


class LocalLLM:
    def __init__(self, model="qwen2.5:14b"):
        self.model = model
        self.host = "127.0.0.1"
        self.port = 11434
        self.telemetry = []

    def generate(
        self,
        system: str,
        data: dict,
        schema: type[BaseModel],
        *,
        step: str = "generate",
        num_ctx: int = 16384,
        num_predict: int = 512,
    ):
        if num_ctx < 1024 or num_predict < 1 or num_predict + 256 >= num_ctx:
            raise ValueError("Invalid local model context/output budget")
        serialized_data = json.dumps(data, ensure_ascii=False)
        prompt_bytes = len(system.encode("utf-8")) + len(
            serialized_data.encode("utf-8")
        )
        if prompt_bytes > 3 * (num_ctx - num_predict - 256):
            raise ValueError("Prompt exceeds the bounded local model context")

        last_error = None

        for attempt in range(2):
            started = time.perf_counter()

            payload = {
                "model": self.model,
                "stream": False,
                "keep_alive": "30m",
                "format": schema.model_json_schema(),
                "options": {
                    "temperature": 0,
                    "num_ctx": num_ctx,
                    "num_predict": num_predict,
                },
                "messages": [
                    {
                        "role": "system",
                        "content": system,
                    },
                    {
                        "role": "user",
                        "content": json.dumps(
                            data, ensure_ascii=False
                        ),
                    },
                ],
            }

            try:
                connection = HTTPConnection(
                    self.host, self.port, timeout=180
                )
                try:
                    connection.request(
                        "POST",
                        "/api/chat",
                        body=json.dumps(payload).encode("utf-8"),
                        headers={
                            "Content-Type": "application/json",
                            "Connection": "close",
                        },
                    )
                    response = connection.getresponse()
                    if response.status != 200:
                        raise ValueError(
                            f"Local Ollama returned HTTP {response.status}"
                        )
                    response_body = response.read(16_000_001)
                    if len(response_body) > 16_000_000:
                        raise ValueError("Local Ollama response is too large")
                    raw = json.loads(response_body)
                finally:
                    connection.close()

                input_tokens = int(raw.get("prompt_eval_count", 0))
                output_tokens = int(raw.get("eval_count", 0))
                if input_tokens + output_tokens > num_ctx:
                    raise ValueError("Local model exceeded the requested context")

                result = schema.model_validate_json(
                    raw["message"]["content"]
                )

                self.telemetry.append({
                    "step": step,
                    "model": self.model,
                    "attempt": attempt + 1,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "latency_sec": round(
                        time.perf_counter() - started, 3
                    ),
                    "status": "ok",
                })

                return result

            except (
                HTTPException,
                OSError,
                TimeoutError,
                ValidationError,
                ValueError,
                KeyError,
                TypeError,
            ) as exc:
                last_error = exc

                self.telemetry.append({
                    "step": step,
                    "model": self.model,
                    "attempt": attempt + 1,
                    "latency_sec": round(
                        time.perf_counter() - started, 3
                    ),
                    "status": "error",
                    "error": str(exc),
                })

                if attempt == 0:
                    time.sleep(0.5)

        raise RuntimeError(
            f"Local LLM failed: {last_error}"
        )
