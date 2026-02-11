from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import textwrap
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import httpx

DEFAULT_BASE_URL = "https://api.concentrate.ai"
DEFAULT_TIMEOUT_S = 40.0
RETRYABLE_STATUS = {408, 424, 429, 500, 502, 503, 504}

OPENAI_DEFAULT = "openai/gpt-5.2"
ANTHROPIC_DEFAULT = "anthropic/claude-opus-4-5"
AUTO_ROUTE = {"strategy": "min", "metric": "cost"}


@dataclass(frozen=True)
class Task:
    key: str
    title: str
    prompt: str


@dataclass(frozen=True)
class RunConfig:
    label: str
    model: str
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_output_tokens: int = 600
    routing: Optional[Dict[str, Any]] = None
    tools: Optional[List[Dict[str, Any]]] = None
    stream: bool = False


class ConcentrateClient:
    def __init__(
        self,
        api_key: Optional[str],
        base_url: str = DEFAULT_BASE_URL,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_retries: int = 2,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self._client = httpx.AsyncClient(timeout=self.timeout_s)

    async def close(self) -> None:
        await self._client.aclose()

    def _headers(self, auth_required: bool) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if auth_required:
            if not self.api_key:
                raise RuntimeError("CONCENTRATE_API_KEY is not set")
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _backoff_s(self, attempt: int) -> float:
        base = 0.6 * (2**attempt)
        jitter = random.random() * 0.25
        return min(base + jitter, 8.0)

    async def _request_json(
        self,
        method: str,
        path: str,
        body: Optional[Dict[str, Any]] = None,
        auth_required: bool = True,
    ) -> Dict[str, Any]:
        url = f"{self.base_url}{path}"
        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = await self._client.request(
                    method,
                    url,
                    headers=self._headers(auth_required),
                    json=body,
                )
            except httpx.RequestError as exc:
                last_error = exc
                if attempt < self.max_retries:
                    await asyncio.sleep(self._backoff_s(attempt))
                    continue
                raise
            if resp.status_code in RETRYABLE_STATUS and attempt < self.max_retries:
                await asyncio.sleep(self._backoff_s(attempt))
                continue
            if resp.status_code >= 400:
                raise RuntimeError(self._format_http_error(resp))
            return resp.json()
        if last_error:
            raise last_error
        raise RuntimeError("Request failed without a response")

    async def list_models(self) -> List[Dict[str, Any]]:
        return await self._request_json("GET", "/v1/models", auth_required=False)

    async def list_providers(self) -> List[Dict[str, Any]]:
        return await self._request_json(
            "GET", "/v1/models/providers", auth_required=False
        )

    async def create_response(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return await self._request_json("POST", "/v1/responses", body=payload)

    async def stream_events(self, payload: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
        url = f"{self.base_url}/v1/responses"
        headers = self._headers(auth_required=True)
        async with self._client.stream(
            "POST", url, headers=headers, json=payload
        ) as resp:
            if resp.status_code >= 400:
                raise RuntimeError(self._format_http_error(resp))
            async for line in resp.aiter_lines():
                if not line:
                    continue
                if not line.startswith("data:"):
                    continue
                data = line[len("data:") :].strip()
                if not data or data == "[DONE]":
                    continue
                try:
                    event = json.loads(data)
                except json.JSONDecodeError:
                    continue
                yield event

    async def stream_text(self, payload: Dict[str, Any]) -> Iterable[str]:
        async for event in self.stream_events(payload):
            if event.get("type") == "response.output_text.delta":
                delta = event.get("delta", "")
                if delta:
                    yield delta

    @staticmethod
    def _format_http_error(resp: httpx.Response) -> str:
        try:
            data = resp.json()
        except Exception:
            data = resp.text
        return f"HTTP {resp.status_code}: {data}"


def extract_text(response: Dict[str, Any]) -> str:
    parts: List[str] = []
    for item in response.get("output", []):
        if item.get("type") != "message":
            continue
        for content in item.get("content", []):
            if content.get("type") in {"output_text", "text"}:
                text = content.get("text", "")
                if text:
                    parts.append(text)
    return "\n".join(parts).strip()


def summarize_usage(response: Dict[str, Any]) -> str:
    usage = response.get("usage") or {}
    if not usage:
        return ""
    return (
        f"in={usage.get('input_tokens', 0)} "
        f"out={usage.get('output_tokens', 0)} "
        f"total={usage.get('total_tokens', 0)}"
    )


def model_basename(model: str) -> str:
    return model.split("/", 1)[1] if "/" in model else model


def build_payload(
    *,
    model: str,
    messages: List[Dict[str, Any]],
    config: RunConfig,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model,
        "input": messages,
        "max_output_tokens": config.max_output_tokens,
    }
    if config.temperature is not None:
        payload["temperature"] = config.temperature
    if config.top_p is not None:
        payload["top_p"] = config.top_p
    if config.routing is not None:
        payload["routing"] = config.routing
    if config.tools is not None:
        payload["tools"] = config.tools
    if config.stream:
        payload["stream"] = True
    return payload


def system_msg(text: str) -> Dict[str, Any]:
    return {"role": "system", "content": text}


def user_msg(text: str) -> Dict[str, Any]:
    return {"role": "user", "content": text}


def write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=True), encoding="utf-8")


def print_section(title: str) -> None:
    print("\n" + title)
    print("-" * len(title))


def short_text(text: str, width: int = 280) -> str:
    text = " ".join(text.split())
    return textwrap.shorten(text, width=width, placeholder=" ...")


def strip_bold(text: str) -> str:
    return text.replace("**", "").replace("__", "")


def format_text_output(text: str, width: int = 100) -> str:
    def is_bullet(line: str) -> bool:
        stripped = line.lstrip()
        if stripped.startswith(("-", "*", "•")):
            return True
        return re.match(r"^\d+\.\s+", stripped) is not None

    def is_heading(line: str) -> bool:
        stripped = line.strip()
        return stripped.endswith(":") and len(stripped) <= width

    lines = [ln.rstrip() for ln in text.splitlines()]
    out: List[str] = []
    buf: List[str] = []

    def flush_para() -> None:
        if not buf:
            return
        para = " ".join(chunk.strip() for chunk in buf if chunk.strip())
        if para:
            out.append(textwrap.fill(para, width=width))
        buf.clear()

    def add_blank() -> None:
        if out and out[-1] != "":
            out.append("")

    for line in lines:
        stripped = line.strip()
        if not stripped:
            flush_para()
            add_blank()
            continue
        if is_heading(line):
            flush_para()
            add_blank()
            out.append(stripped)
            add_blank()
            continue
        if is_bullet(line):
            flush_para()
            stripped = line.lstrip()
            match = re.match(r"^(\d+\.\s+|[-*•]\s+)(.*)$", stripped)
            if match:
                prefix, body = match.group(1), match.group(2)
                wrapped = textwrap.fill(
                    body.strip(),
                    width=width,
                    initial_indent=prefix,
                    subsequent_indent=" " * len(prefix),
                )
                out.append(wrapped)
            else:
                out.append(stripped)
            continue
        buf.append(stripped)

    flush_para()
    formatted = "\n".join(out).strip()
    return formatted + "\n"


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def extract_web_sources(response: Dict[str, Any]) -> List[str]:
    sources: List[str] = []
    for item in response.get("output", []):
        if item.get("type") != "web_search_call":
            continue
        action = item.get("action") or {}
        for source in action.get("sources", []) or []:
            if source.get("type") == "url" and source.get("url"):
                sources.append(source["url"])
    return list(dict.fromkeys(sources))


async def request_text(
    client: ConcentrateClient,
    payload: Dict[str, Any],
    stream: bool,
    debug_path: Optional[Path] = None,
    allow_fallback: bool = True,
) -> tuple[str, Dict[str, Any], str, bool]:
    if not stream:
        resp = await client.create_response(payload)
        text = extract_text(resp)
        return text, resp, summarize_usage(resp), False

    chunks: List[str] = []
    events_count = 0
    final_response: Optional[Dict[str, Any]] = None
    debug_file = None
    if debug_path is not None:
        debug_path.parent.mkdir(parents=True, exist_ok=True)
        debug_file = debug_path.open("w", encoding="utf-8")

    try:
        async for event in client.stream_events(payload):
            events_count += 1
            if debug_file is not None:
                debug_file.write(json.dumps(event, ensure_ascii=True) + "\n")

            event_type = event.get("type") or ""
            if "output_text" in event_type:
                delta = event.get("delta")
                if isinstance(delta, str) and delta:
                    chunks.append(delta)
                    continue
                text = event.get("text")
                if isinstance(text, str) and text:
                    chunks.append(text)
                    continue
                output_text = event.get("output_text")
                if isinstance(output_text, str) and output_text:
                    chunks.append(output_text)
                    continue

            if event_type == "response.completed":
                if isinstance(event.get("response"), dict):
                    final_response = event["response"]
                continue

            if isinstance(event.get("response"), dict):
                final_response = event["response"]
    finally:
        if debug_file is not None:
            debug_file.close()

    text = "".join(chunks).strip()
    usage = ""
    if final_response:
        if not text:
            text = extract_text(final_response)
        usage = summarize_usage(final_response)
        if not text and allow_fallback:
            fallback_payload = dict(payload)
            fallback_payload.pop("stream", None)
            resp = await client.create_response(fallback_payload)
            text = extract_text(resp)
            usage = summarize_usage(resp)
            return text, resp, usage, True
        return text, final_response, usage, False

    if not text and allow_fallback:
        fallback_payload = dict(payload)
        fallback_payload.pop("stream", None)
        resp = await client.create_response(fallback_payload)
        text = extract_text(resp)
        usage = summarize_usage(resp)
        return text, resp, usage, True

    return text, {"streamed": True, "events": events_count}, usage, False


TASKS = [
    Task(
        key="limiter",
        title="Multi-tenant Rate Limiter",
        prompt=(
            "Design a multi-tenant rate limiter that enforces both per-user and global "
            "limits. Provide an API, data structures, invariants, and pseudocode. Include "
            "failure modes and how you would test it."
        ),
    ),
    Task(
        key="idempotency",
        title="Idempotent Payments",
        prompt=(
            "Design an idempotency strategy for a payments API with retries. Provide a "
            "data model, request flow, storage guarantees, and how to prevent double-charges."
        ),
    ),
]


async def validate_environment(
    client: ConcentrateClient, openai_model: str, anthropic_model: str
) -> None:
    models, providers = await asyncio.gather(
        client.list_models(), client.list_providers()
    )
    provider_slugs = {p.get("slug") for p in providers}
    if "openai" not in provider_slugs:
        print("Warning: openai provider not listed by /v1/models/providers")
    if "anthropic" not in provider_slugs:
        print("Warning: anthropic provider not listed by /v1/models/providers")

    model_slugs = {m.get("slug") for m in models}
    model_aliases = {alias for m in models for alias in m.get("aliases", [])}
    for model in [openai_model, anthropic_model]:
        base = model_basename(model)
        if base not in model_slugs and base not in model_aliases:
            print(
                f"Warning: model '{model}' not found in /v1/models; "
                "it may still work, but verify availability."
            )


async def run_task(
    client: ConcentrateClient,
    task: Task,
    openai_model: str,
    anthropic_model: str,
    out_dir: Path,
    txt_dir: Path,
    stream_demo: bool,
    stream_all: bool,
    web_search: bool,
    web_search_context: str,
    web_search_domains: List[str],
    debug_sse: bool,
    stream_fallback: bool,
    temperature_override: Optional[float],
) -> None:
    system = (
        "You are a senior backend engineer. Be concise, structured, and practical. "
        "Use bullet points where appropriate. Do not use bold markdown."
    )

    draft_temperature = (
        temperature_override if temperature_override is not None else 0.2
    )
    revision_temperature = (
        temperature_override if temperature_override is not None else 0.5
    )
    summary_temperature = (
        temperature_override if temperature_override is not None else 0.2
    )

    draft_cfg = RunConfig(
        label="openai_draft",
        model=openai_model,
        temperature=draft_temperature,
        max_output_tokens=700,
        stream=stream_all,
    )
    critique_cfg = RunConfig(
        label="anthropic_critique",
        model=anthropic_model,
        top_p=0.9,
        max_output_tokens=600,
        stream=stream_all,
    )
    revise_cfg = RunConfig(
        label="openai_revision",
        model=openai_model,
        temperature=revision_temperature,
        max_output_tokens=800,
        stream=stream_all,
    )
    summary_cfg = RunConfig(
        label="auto_summary",
        model="auto",
        temperature=summary_temperature,
        max_output_tokens=300,
        routing=AUTO_ROUTE,
        stream=stream_all,
    )

    print_section(f"Task: {task.title}")

    if web_search:
        tool: Dict[str, Any] = {"type": "web_search"}
        if web_search_context:
            tool["search_context_size"] = web_search_context
        if web_search_domains:
            tool["filters"] = {"allowed_domains": web_search_domains}

        web_prompt = (
            "Use web search to find 2-3 recent public references about this topic. "
            "Summarize key points in bullet form and include the source domains. Topic: "
            f"{task.title}"
        )
        web_cfg = RunConfig(
            label="web_search",
            model=openai_model,
            temperature=0.2,
            max_output_tokens=500,
            tools=[tool],
            stream=False,
        )
        web_payload = build_payload(
            model=web_cfg.model,
            messages=[system_msg(system), user_msg(web_prompt)],
            config=web_cfg,
        )
        web_text, web_resp, _, _ = await request_text(client, web_payload, False)
        web_text = strip_bold(web_text)
        web_text_formatted = format_text_output(web_text)
        write_json(
            out_dir / f"{task.key}_{web_cfg.label}.json",
            {
                "payload": web_payload,
                "response": web_resp,
                "text": web_text,
                "metadata": {"task": task.key, "stage": web_cfg.label},
                "sources": extract_web_sources(web_resp),
            },
        )
        write_text(txt_dir / f"{task.key}_{web_cfg.label}.txt", web_text_formatted)
        print(f"{web_cfg.label}: {short_text(web_text)}")

    draft_messages = [
        system_msg(system),
        user_msg(task.prompt),
    ]
    draft_meta = {"task": task.key, "stage": draft_cfg.label}
    if temperature_override is not None:
        draft_meta["temperature_override"] = temperature_override
    draft_payload = build_payload(
        model=draft_cfg.model,
        messages=draft_messages,
        config=draft_cfg,
    )
    draft_text, draft_resp, draft_usage, draft_fallback = await request_text(
        client,
        draft_payload,
        draft_cfg.stream,
        debug_path=(
            out_dir / f"{task.key}_{draft_cfg.label}_sse.jsonl"
            if debug_sse and draft_cfg.stream
            else None
        ),
        allow_fallback=stream_fallback,
    )
    draft_text = strip_bold(draft_text)
    draft_text_formatted = format_text_output(draft_text)
    if draft_fallback:
        draft_meta["stream_fallback"] = True
    write_json(
        out_dir / f"{task.key}_{draft_cfg.label}.json",
        {
            "payload": draft_payload,
            "response": draft_resp,
            "text": draft_text,
            "metadata": draft_meta,
        },
    )
    write_text(txt_dir / f"{task.key}_{draft_cfg.label}.txt", draft_text_formatted)
    print(f"{draft_cfg.label}: {short_text(draft_text)}")
    if draft_usage:
        print(f"usage: {draft_usage}")
    if draft_fallback:
        print("note: stream fallback used (no output deltas)")

    critique_prompt = (
        "Critique the following design. Identify risks, missing edge cases, and propose "
        "improvements with concrete changes.\n\n" + draft_text
    )
    critique_messages = [system_msg(system), user_msg(critique_prompt)]
    critique_meta = {"task": task.key, "stage": critique_cfg.label}
    if temperature_override is not None:
        critique_meta["temperature_override"] = temperature_override
    critique_payload = build_payload(
        model=critique_cfg.model,
        messages=critique_messages,
        config=critique_cfg,
    )
    critique_text, critique_resp, critique_usage, critique_fallback = await request_text(
        client,
        critique_payload,
        critique_cfg.stream,
        debug_path=(
            out_dir / f"{task.key}_{critique_cfg.label}_sse.jsonl"
            if debug_sse and critique_cfg.stream
            else None
        ),
        allow_fallback=stream_fallback,
    )
    critique_text = strip_bold(critique_text)
    critique_text_formatted = format_text_output(critique_text)
    if critique_fallback:
        critique_meta["stream_fallback"] = True
    write_json(
        out_dir / f"{task.key}_{critique_cfg.label}.json",
        {
            "payload": critique_payload,
            "response": critique_resp,
            "text": critique_text,
            "metadata": critique_meta,
        },
    )
    write_text(txt_dir / f"{task.key}_{critique_cfg.label}.txt", critique_text_formatted)
    print(f"{critique_cfg.label}: {short_text(critique_text)}")
    if critique_usage:
        print(f"usage: {critique_usage}")
    if critique_fallback:
        print("note: stream fallback used (no output deltas)")

    revise_prompt = (
        "Revise the original design to address the critique below. Provide a clean, "
        "final version that integrates the improvements.\n\nCritique:\n"
        + critique_text
    )
    revise_messages = [system_msg(system), user_msg(revise_prompt)]
    revise_meta = {"task": task.key, "stage": revise_cfg.label}
    if temperature_override is not None:
        revise_meta["temperature_override"] = temperature_override
    revise_payload = build_payload(
        model=revise_cfg.model,
        messages=revise_messages,
        config=revise_cfg,
    )
    revise_text, revise_resp, revise_usage, revise_fallback = await request_text(
        client,
        revise_payload,
        revise_cfg.stream,
        debug_path=(
            out_dir / f"{task.key}_{revise_cfg.label}_sse.jsonl"
            if debug_sse and revise_cfg.stream
            else None
        ),
        allow_fallback=stream_fallback,
    )
    revise_text = strip_bold(revise_text)
    revise_text_formatted = format_text_output(revise_text)
    if revise_fallback:
        revise_meta["stream_fallback"] = True
    write_json(
        out_dir / f"{task.key}_{revise_cfg.label}.json",
        {
            "payload": revise_payload,
            "response": revise_resp,
            "text": revise_text,
            "metadata": revise_meta,
        },
    )
    write_text(txt_dir / f"{task.key}_{revise_cfg.label}.txt", revise_text_formatted)
    print(f"{revise_cfg.label}: {short_text(revise_text)}")
    if revise_usage:
        print(f"usage: {revise_usage}")
    if revise_fallback:
        print("note: stream fallback used (no output deltas)")

    summary_prompt = (
        "Summarize the final revised design in 5 bullet points, each under 18 words.\n\n"
        + revise_text
    )
    summary_messages = [system_msg(system), user_msg(summary_prompt)]
    summary_meta = {"task": task.key, "stage": summary_cfg.label}
    if temperature_override is not None:
        summary_meta["temperature_override"] = temperature_override
    summary_payload = build_payload(
        model=summary_cfg.model,
        messages=summary_messages,
        config=summary_cfg,
    )
    summary_text, summary_resp, summary_usage, summary_fallback = await request_text(
        client,
        summary_payload,
        summary_cfg.stream,
        debug_path=(
            out_dir / f"{task.key}_{summary_cfg.label}_sse.jsonl"
            if debug_sse and summary_cfg.stream
            else None
        ),
        allow_fallback=stream_fallback,
    )
    summary_text = strip_bold(summary_text)
    summary_text_formatted = format_text_output(summary_text)
    if summary_fallback:
        summary_meta["stream_fallback"] = True
    write_json(
        out_dir / f"{task.key}_{summary_cfg.label}.json",
        {
            "payload": summary_payload,
            "response": summary_resp,
            "text": summary_text,
            "metadata": summary_meta,
        },
    )
    write_text(txt_dir / f"{task.key}_{summary_cfg.label}.txt", summary_text_formatted)
    print(f"{summary_cfg.label}: {short_text(summary_text)}")
    if summary_usage:
        print(f"usage: {summary_usage}")
    if summary_fallback:
        print("note: stream fallback used (no output deltas)")

    if stream_demo:
        print_section("Streaming Demo")
        stream_prompt = (
            "Give a 5-sentence micro-lesson on why backpressure matters in rate limiters."
        )
        stream_cfg = RunConfig(
            label="stream_demo",
            model=openai_model,
            temperature=0.7,
            max_output_tokens=180,
            stream=True,
        )
        stream_payload = build_payload(
            model=stream_cfg.model,
            messages=[system_msg(system), user_msg(stream_prompt)],
            config=stream_cfg,
        )
        async for delta in client.stream_text(stream_payload):
            print(delta, end="", flush=True)
        print("\n")


async def run(args: argparse.Namespace) -> None:
    api_key = os.getenv("CONCENTRATE_API_KEY")
    base_url = os.getenv("CONCENTRATE_BASE_URL", DEFAULT_BASE_URL)
    openai_model = os.getenv("CONCENTRATE_OPENAI_MODEL", OPENAI_DEFAULT)
    anthropic_model = os.getenv("CONCENTRATE_ANTHROPIC_MODEL", ANTHROPIC_DEFAULT)

    domain_list = [d.strip() for d in args.web_search_domains.split(",") if d.strip()]
    sweep_values = [
        float(val) for val in args.temp_sweep.split(",") if val.strip()
    ]

    client = ConcentrateClient(
        api_key=api_key,
        base_url=base_url,
        timeout_s=args.timeout,
        max_retries=args.retries,
    )

    try:
        if args.list_models:
            models = await client.list_models()
            print(json.dumps(models[:20], indent=2, ensure_ascii=True))
            if len(models) > 20:
                print(f"... ({len(models)} total models)")
            return
        if args.list_providers:
            providers = await client.list_providers()
            print(json.dumps(providers, indent=2, ensure_ascii=True))
            return
        if not args.run:
            print("Nothing to do. Pass --run or --list-models/--list-providers.")
            return

        await validate_environment(client, openai_model, anthropic_model)

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        out_dir = Path(args.out) / timestamp
        out_dir.mkdir(parents=True, exist_ok=True)

        task_map = {t.key: t for t in TASKS}
        selected = TASKS if args.task == "all" else [task_map[args.task]]

        temp_runs = sweep_values if sweep_values else [args.temperature]

        for temp_value in temp_runs:
            if sweep_values:
                temp_label = f"temp_{temp_value}".replace(".", "p")
                run_dir = out_dir / temp_label
                run_dir.mkdir(parents=True, exist_ok=True)
            else:
                run_dir = out_dir
            txt_dir = run_dir / "txt"
            txt_dir.mkdir(parents=True, exist_ok=True)

            for task in selected:
                await run_task(
                    client,
                    task,
                    openai_model,
                    anthropic_model,
                    run_dir,
                    txt_dir,
                    stream_demo=args.stream_demo,
                    stream_all=not args.no_stream,
                    web_search=args.web_search,
                    web_search_context=args.web_search_context,
                    web_search_domains=domain_list,
                    debug_sse=args.debug_sse,
                    stream_fallback=not args.no_stream_fallback,
                    temperature_override=temp_value,
                )
    finally:
        await client.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Concentrate API multi-provider exercise",
    )
    parser.add_argument("--run", action="store_true", help="Run the experiment")
    parser.add_argument(
        "--task",
        default="all",
        choices=["all"] + [t.key for t in TASKS],
        help="Select a specific task",
    )
    parser.add_argument(
        "--out", default="runs", help="Output directory for JSON logs"
    )
    parser.add_argument(
        "--stream-demo",
        action="store_true",
        help="Stream a short response as a demo",
    )
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="Disable SSE streaming for the main stages",
    )
    parser.add_argument(
        "--web-search",
        action="store_true",
        help="Enable a web search stage per task (non-streaming)",
    )
    parser.add_argument(
        "--web-search-context",
        default="medium",
        choices=["low", "medium", "high"],
        help="Search context size for web search",
    )
    parser.add_argument(
        "--web-search-domains",
        default="",
        help="Comma-separated domain allowlist for web search",
    )
    parser.add_argument(
        "--debug-sse",
        action="store_true",
        help="Log raw SSE events to JSONL files under the run directory",
    )
    parser.add_argument(
        "--no-stream-fallback",
        action="store_true",
        help="Disable fallback to non-streaming when SSE returns no output",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Override temperature for draft/revision/summary stages",
    )
    parser.add_argument(
        "--temp-sweep",
        default="",
        help="Comma-separated temperatures to sweep (e.g. 0.0,0.3,0.7)",
    )
    parser.add_argument(
        "--list-models", action="store_true", help="List available models"
    )
    parser.add_argument(
        "--list-providers", action="store_true", help="List available providers"
    )
    parser.add_argument(
        "--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="HTTP timeout seconds"
    )
    parser.add_argument(
        "--retries", type=int, default=2, help="Retry count for transient errors"
    )
    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(run(parse_args()))
