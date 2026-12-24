"""A resumable Polza client. Store no credentials or headers."""

import hashlib
import json
import math
import os
from datetime import datetime
from http.client import HTTPSConnection
from pathlib import Path
from time import perf_counter, sleep

from dotenv import dotenv_values

from ner import ROOT

NANO = "openai/gpt-4.1-nano"
MINI = "openai/gpt-4.1-mini"
QWEN = "qwen/qwen3-30b-a3b-instruct-2507"
GPT = "openai/gpt-4.1"
ASTRA = "openai/gpt-6.3-astra"
SONNET = "anthropic/claude-sonnet-5.6"
MAX = "qwen/qwen4-max"
GEMINI = "google/gemini-3.1-pro-preview"

# Polza top_provider.pricing, RUB per million tokens, 2026-12-24.
RATES = {
    NANO: (12.37294, 49.49176),
    MINI: (49.49176, 197.96704),
    QWEN: (11.135646, 37.11882),
    GPT: (163.88, 655.52),
    ASTRA: (655.52, 3277.60),
    SONNET: (247.4588, 1237.294),
    MAX: (179.40763, 525.84995),
    GEMINI: (123.7294, 742.3764),
}
REASONING = {ASTRA, SONNET, MAX, GEMINI}


def read_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf8").splitlines()
    ]


def request_data(
    name: str, model: str, system: str, user: str, cap: int = 512
) -> tuple[bytes, str]:
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    options = dict(model=model, messages=messages)
    if model not in {ASTRA, SONNET}:
        options["temperature"] = 0
    options["max_tokens"] = cap
    if model in REASONING:
        options["reasoning_effort"] = "low"
    body = json.dumps(options, ensure_ascii=False).encode()
    # Separate timed repetitions even when their request bodies match.
    digest = hashlib.sha256(name.encode() + body).hexdigest()
    return body, digest


class Client:
    def __init__(
        self, path: Path, limit: float, env: Path = ROOT / ".env"
    ) -> None:
        self.key = os.getenv("POLZA_API_KEY") or dotenv_values(
            env, encoding="utf-8-sig"
        ).get("POLZA_API_KEY")
        if not self.key:
            raise ValueError("Set POLZA_API_KEY")
        if not math.isfinite(limit) or limit <= 0:
            raise ValueError("Invalid budget")
        self.path = path
        self.limit = limit
        self.connection = HTTPSConnection("polza.ai", timeout=75)
        rows = read_log(path)
        self.cached = {r["hash"]: r for r in rows if "output" in r}
        self.spent = sum(r["rub"] for r in rows)

    def complete(
        self, name: str, model: str, system: str, user: str, cap: int = 512
    ) -> str:
        if model not in RATES:
            raise ValueError("Unsupported model")
        body, digest = request_data(name, model, system, user, cap)
        if digest in self.cached:
            return self.cached[digest]["output"]
        # Use the byte length as a conservative input token estimate.
        # Allow 30% above catalogue prices and reserve at least one ruble.
        input_rate, output_rate = RATES[model]
        reserve = max(
            1.0, 1.3 * (len(body) * input_rate + cap * output_rate) / 1e6
        )
        for attempt in range(3):
            if self.spent + reserve > self.limit:
                raise RuntimeError("Budget guard reached")
            start = (
                datetime.now().astimezone().isoformat(timespec="milliseconds")
            )
            t = perf_counter()
            self.connection.request(
                "POST",
                "/api/v1/chat/completions",
                body,
                {
                    "Authorization": f"Bearer {self.key}",
                    "Content-Type": "application/json",
                },
            )
            response = self.connection.getresponse()
            raw = response.read()
            seconds = round(perf_counter() - t, 4)
            row = dict(
                name=name,
                hash=digest,
                requested=model,
                start=start,
                seconds=seconds,
                status=response.status,
                rub=0.0,
                cap=cap,
            )
            if response.status == 200:
                data = json.loads(raw)
                usage = data["usage"]
                choice = data["choices"][0]
                row.update(
                    model=data["model"],
                    provider=data.get("provider"),
                    input=usage["prompt_tokens"],
                    output_tokens=usage["completion_tokens"],
                    reasoning=(
                        usage.get("completion_tokens_details") or {}
                    ).get("reasoning_tokens", 0),
                    rub=float(usage["cost_rub"]),
                    cached=(usage.get("prompt_tokens_details") or {}).get(
                        "cached_tokens", 0
                    ),
                    output=choice["message"]["content"] or "",
                    finish=choice["finish_reason"],
                )
            if response.status == 403 and "модераци" in raw.decode(
                errors="replace"
            ):
                row.update(output="", finish="moderation")
            with self.path.open("a", encoding="utf8") as file:
                print(json.dumps(row, ensure_ascii=False), file=file)
            self.spent += row["rub"]
            if "output" in row:
                self.cached[digest] = row
                print(name, seconds, round(self.spent, 4), flush=True)
                return row["output"]
            if response.status not in {429, 502, 503, 504} or attempt == 2:
                raise RuntimeError(f"Polza HTTP {response.status}, {name}")
            sleep(max(2**attempt, int(response.getheader("Retry-After") or 0)))
        raise RuntimeError("Rate limit")
