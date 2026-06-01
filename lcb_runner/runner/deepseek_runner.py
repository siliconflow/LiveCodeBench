import os
import time
import numpy as np
import httpx

try:
    import openai
    from openai import OpenAI
except ImportError as e:
    pass

from lcb_runner.runner.base_runner import BaseRunner

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API") or os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_API_URL = os.getenv("DEEPSEEK_API_URL") or "https://api.deepseek.com"
MAX_RETRIES = int(os.getenv("MAX_RETRIES", 3))


class DeepSeekRunner(BaseRunner):
    client = None

    def _get_client(self):
        if self.client is None:
            if self.args.internal_auth:
                self.client = OpenAI(
                    api_key="dummy-key",
                    base_url=DEEPSEEK_API_URL,
                    default_headers={"X-MaaS-Auth-Token": DEEPSEEK_API_KEY},
                )
                if "extra_body" in self.client_kwargs:
                    extra_body = self.client_kwargs["extra_body"]
                    thinking = extra_body.pop("thinking", {})
                    thinking_type = thinking.get("type", "")
                    if thinking_type == "enabled":
                        extra_body["enable_thinking"] = True
                    elif thinking_type == "disabled":
                        extra_body["enable_thinking"] = False

            else:
                self.client = OpenAI(
                    api_key=DEEPSEEK_API_KEY,
                    base_url=DEEPSEEK_API_URL,
                )
        return self.client

    def __init__(self, args, model):
        super().__init__(args, model)

        self.client_kwargs: dict[str | str] = {
            "model": args.model,
            "temperature": args.temperature,
            "max_completion_tokens": args.max_tokens,
            "top_p": args.top_p,
            "frequency_penalty": 0,
            "presence_penalty": 0,
            "n": 1,
            "timeout": httpx.Timeout(
                connect=60.0,
                read=float(args.openai_timeout),
                write=60.0,
                pool=60.0,
            ),
            "extra_body": {
                "thinking": {"type": "enabled"},  # {"type": "enabled"} or {"type": "disabled"}
                "reasoning_effort": "max",
            },
        }

        self.retryable_exceptions = (
            openai.APIError,
            openai.RateLimitError,
            openai.InternalServerError,
            openai.OpenAIError,
            openai.APIStatusError,
            openai.APITimeoutError,
            openai.APIConnectionError,
            httpx.ReadTimeout,
            httpx.ConnectTimeout,
            httpx.PoolTimeout,
        )

    def _run_single(self, prompt: list[dict[str, str]], idx: int) -> list[str]:
        assert isinstance(prompt, list)
        pid = os.getpid()
        retry_sleep_seconds = 10

        def __run_single(retries_left):
            try:
                print(
                    f"[PID {pid}][Task {idx}] sending streaming request (retries_left={retries_left}/{MAX_RETRIES})...",
                    flush=True,
                )

                start_time = time.monotonic()
                stream = self._get_client().chat.completions.create(
                    messages=prompt,
                    stream=True,
                    stream_options={"include_usage": True},
                    **self.client_kwargs,
                )

                chunk_count = 0
                reasoning_content = ""
                content = ""
                first_token_time = None
                complete_time = None
                decode_times = None
                prev_decode_time = None
                prompt_tokens = None
                completion_tokens = 0
                reasoning_tokens = 0
                thinking_begin = False
                thinking_end = False
                last_print_time = start_time
                print_streaming_every_seconds = 60

                for chunk in stream:
                    now = time.monotonic()

                    if chunk.usage:
                        if prompt_tokens is None:
                            prompt_tokens = chunk.usage.prompt_tokens

                        assert chunk.usage.completion_tokens >= completion_tokens
                        completion_tokens = chunk.usage.completion_tokens

                        if (
                            hasattr(chunk.usage, "completion_tokens_details")
                            and chunk.usage.completion_tokens_details
                        ):
                            details = chunk.usage.completion_tokens_details
                            assert details.reasoning_tokens >= reasoning_tokens
                            reasoning_tokens = details.reasoning_tokens

                    if len(chunk.choices) == 0:
                        continue

                    choice = chunk.choices[0]

                    if choice.finish_reason is not None:
                        complete_time = now
                        continue

                    delta = chunk.choices[0].delta
                    if hasattr(delta, "reasoning_content") and delta.reasoning_content:
                        reasoning_content += delta.reasoning_content
                        thinking_begin = True
                    elif delta.content:
                        content += delta.content
                        thinking_end = True
                    else:
                        continue

                    if first_token_time is None:
                        first_token_time = now
                        prev_decode_time = now
                        decode_time = []
                        decode_times = decode_time

                    dt = now - prev_decode_time
                    prev_decode_time = now
                    decode_times.append(dt)

                    elapsed = now - last_print_time
                    if (
                        print_streaming_every_seconds > 0
                        and elapsed >= print_streaming_every_seconds
                    ):
                        total_elapsed = now - start_time
                        avg = np.mean(decode_times) * 1000
                        median = np.median(decode_times) * 1000
                        print(
                            f"[PID {pid}][Task {idx}] streaming... "
                            f"| received chunks: {chunk_count} "
                            f"| reasoning_length: {len(reasoning_content)}, content_length: {len(content)} "
                            f"| elapsed: {total_elapsed:.3f} (s) "
                            f"| avg_time_per_chunk: {avg:.3f}, median_time_per_chunk: {median:.3f} (ms) ",
                            flush=True,
                        )
                        last_print_time = now
                        decode_times = []

                    chunk_count += 1

                end_time = time.monotonic()
                total_duration = end_time - start_time

                ttft = 0.0
                tps = 0.0

                if first_token_time is not None:
                    ttft = first_token_time - start_time
                    if complete_time is not None:
                        tps = completion_tokens / (complete_time - first_token_time)

                print(
                    f"[PID {pid}][Task {idx}] COMPLETED "
                    f"| Total duration: {total_duration:.2f} (s) "
                    f"| TTFT: {ttft:.3f} (s) "
                    f"| TPS: {tps:.2f} (tokens/s) "
                    f"| prompt_tokens: {prompt_tokens}, completion_tokens: {completion_tokens}, reasoning_tokens: {reasoning_tokens} "
                    f"| reasoning_length: {len(reasoning_content)}, content_length: {len(content)} "
                    f"| total_chunks: {chunk_count} "
                    f"| content_preview: {content[:200]}",
                    flush=True,
                )

                return content

            except self.retryable_exceptions as e:
                if retries_left <= 0:
                    print(f"[PID {pid}][Task {idx}] Max retries exhausted, giving up.", flush=True)
                    raise

                print(f"[PID {pid}][Task {idx}] Exception: ", repr(e), flush=True)
                print(f"[PID {pid}][Task {idx}] Sleeping for {retry_sleep_seconds} seconds...", flush=True)
                print(f"[PID {pid}][Task {idx}] Consider reducing the number of parallel processes.", flush=True)
                time.sleep(retry_sleep_seconds)
                return __run_single(retries_left - 1)
            except Exception as e:
                print(f"[PID {pid}][Task {idx}] Failed to run the model for {prompt}!", flush=True)
                print(f"[PID {pid}][Task {idx}] Exception: ", repr(e), flush=True)
                raise e

        outputs = []
        try:
            for _ in range(self.args.n):
                outputs.append(__run_single(MAX_RETRIES))
        except Exception as e:
            raise e
        return outputs
