"""Local retrieval helpers for the final experiment notebooks."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def load_json(path: Path) -> Any:
    """Load JSON from a path."""
    return json.loads(path.read_text())


def iter_json_array(path: Path, chunk_size: int = 1024 * 1024):
    """Yield items from a top-level JSON array without loading the full file."""
    decoder = json.JSONDecoder()
    buffer = ""
    started = False
    finished = False

    with path.open() as f:
        while not finished:
            chunk = f.read(chunk_size)
            if not chunk and not buffer.strip():
                break
            buffer += chunk

            while True:
                stripped = buffer.lstrip()
                if not started:
                    if not stripped:
                        break
                    if stripped[0] != "[":
                        raise ValueError(f"{path} must contain a top-level JSON array")
                    buffer = stripped[1:]
                    started = True
                    continue

                stripped = buffer.lstrip()
                if not stripped:
                    buffer = stripped
                    break
                if stripped[0] == "]":
                    finished = True
                    buffer = stripped[1:]
                    break
                if stripped[0] == ",":
                    buffer = stripped[1:]
                    continue

                try:
                    item, index = decoder.raw_decode(stripped)
                except json.JSONDecodeError:
                    if not chunk:
                        raise
                    buffer = stripped
                    break

                yield item
                buffer = stripped[index:]


def load_json_array_sample(path: Path, limit: int | None = None) -> list[Any]:
    """Load up to limit items from a top-level JSON array."""
    if limit is None:
        return load_json(path)

    items = []
    for item in iter_json_array(path):
        items.append(item)
        if len(items) >= limit:
            break
    return items


def load_bm25_query_map(path: Path) -> dict[str, dict[str, Any]]:
    """Load generated BM25 keyword records keyed by case id."""
    records: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return records

    with path.open() as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            case_id = record.get("case_id") or record.get("id")
            if not case_id:
                raise ValueError(f"Missing case_id/id in {path} line {line_number}")
            records[str(case_id)] = record
    return records


def apply_bm25_queries(
    cases: list[dict[str, Any]],
    bm25_query_map: dict[str, dict[str, Any]],
    *,
    field: str = "bm25_query",
) -> list[dict[str, Any]]:
    """Return case copies with generated BM25 queries attached by case id."""
    enriched = []
    for case in cases:
        output_case = dict(case)
        record = bm25_query_map.get(str(case.get("id")))
        if record and record.get("bm25_query"):
            output_case[field] = record["bm25_query"]
        enriched.append(output_case)
    return enriched


def flatten_tool_library(tool_library: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten canonical server/tool records to one row per tool."""
    rows = []
    for server in tool_library:
        for tool in server.get("tools", []):
            rows.append(
                {
                    "server_name": server["name"],
                    "server_description": server.get("description", ""),
                    "tool_name": tool["name"],
                    "tool_description": tool.get("description", ""),
                    "parameter": tool.get("parameter", {}),
                    "key": f"{server['name']}/{tool['name']}",
                }
            )
    return rows


def tool_document(tool: dict[str, Any]) -> str:
    """Build searchable text for a tool."""
    parts = [
        tool["server_name"],
        tool.get("server_description", ""),
        tool["tool_name"],
        tool.get("tool_description", ""),
    ]
    params = tool.get("parameter", {})
    if isinstance(params, dict) and params:
        parts.append("Parameters: " + ", ".join(sorted(params)))
        parts.extend(str(value) for value in params.values())
    return " ".join(part for part in parts if part)


def tokenize(text: str) -> list[str]:
    """Tokenize text for BM25."""
    return re.findall(r"\w+", text.lower())


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Combine ranked lists with reciprocal-rank fusion."""
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, key in enumerate(ranking):
            scores[key] += 1.0 / (k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)


def hit_at_k(ranking: list[str], target_key: str, k: int) -> bool:
    """Return whether target appears in top k."""
    return target_key in ranking[:k]


def rank_of(ranking: list[str], target_key: str) -> int | None:
    """Return 1-based rank for target, or None if missing."""
    try:
        return ranking.index(target_key) + 1
    except ValueError:
        return None


def recall_at_k(rows: list[dict[str, Any]], k: int) -> float:
    """Compute recall@k from result rows containing rank."""
    if not rows:
        return 0.0
    return sum(row["rank"] is not None and row["rank"] <= k for row in rows) / len(rows)


def deterministic_sample(items: list[Any], n: int, seed: int) -> list[Any]:
    """Sample without replacement with a deterministic NumPy RNG."""
    if n >= len(items):
        return list(items)
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(items), size=n, replace=False)
    return [items[int(index)] for index in indices]
