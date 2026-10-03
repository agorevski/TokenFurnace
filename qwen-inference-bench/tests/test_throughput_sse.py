import json
import asyncio

import httpx

from src.metrics.throughput import RequestSpec, stream_completion


class AsyncLines(httpx.AsyncByteStream):
    def __init__(self, lines):
        self.lines = lines

    async def __aiter__(self):
        for line in self.lines:
            yield line.encode() if isinstance(line, str) else line


def test_stream_completion_parses_sse_timings_and_usage():
    asyncio.run(_run_stream_completion_parse_test())


async def _run_stream_completion_parse_test():
    lines = [
        'data: {"choices":[{"text":"hello","finish_reason":null}]}\n\n',
        'data: {"choices":[{"text":" world","finish_reason":null}]}\n\n',
        'data: ' + json.dumps({"choices":[{"text":"","finish_reason":"length"}], "usage":{"prompt_tokens":5,"completion_tokens":2}, "timings":{"prompt_n":5,"prompt_ms":10.0,"predicted_per_second":42.0,"cache_n":0}, "tokens_predicted":2, "tokens_evaluated":5}) + '\n\n',
        'data: [DONE]\n\n',
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["stream"] is True
        assert body["temperature"] == 0
        assert body["stream_options"] == {"include_usage": True}
        assert body["ignore_eos"] is True
        assert body["cache_prompt"] is False
        return httpx.Response(200, stream=AsyncLines(lines))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        metrics = await stream_completion(client, "http://test", RequestSpec("prompt", 2, cache_prompt=False))

    assert metrics.error is None
    assert metrics.prompt_tokens == 5
    assert metrics.completion_tokens == 2
    assert metrics.finish_reason == "length"
    assert metrics.chunk_count == 2
    assert metrics.content_chars == len("hello world")
    assert metrics.ttft_ms is not None
    assert len(metrics.itl_ms) == 1
    assert metrics.server_timings["predicted_per_second"] == 42.0
    assert metrics.server_timings["tokens_predicted"] == 2
