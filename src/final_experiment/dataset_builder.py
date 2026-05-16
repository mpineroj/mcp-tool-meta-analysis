"""Build canonical tool-library and retrieval-case artifacts from MCP-Flow."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None


SPLIT_THRESHOLDS = (70, 85)
SPLITS = ("train", "val", "test")
FINAL_EXPERIMENT_ROOT = Path(__file__).resolve().parents[2]
MCP_TOOLS_ROOT = FINAL_EXPERIMENT_ROOT.parent
ANTHROPIC_MAX_BATCH_REQUESTS = 100_000
ANTHROPIC_MAX_BATCH_BYTES = 256 * 1024 * 1024
DEFAULT_BM25_BATCH_BYTES = 240 * 1024 * 1024

KEYWORD_EXTRACTION_SYSTEM = """
You are a search query optimizer for an MCP tool library.
Given a user's natural language request, extract 5-10 BM25 search keywords
that will match relevant tool names, descriptions, and parameter names.

Rules:
- Output ONLY a space-separated list of keywords, nothing else
- Use technical/API vocabulary, not conversational language
- Include both the action verb root and the domain noun
- Include likely parameter names (e.g. "file_path", "repo", "query")
- Strip stop words, articles, and filler phrases

Examples:
User: "I want to check what issues are open in my GitHub repo"
Keywords: github issues list repository open state filter

User: "send a message to my teammate on Slack"
Keywords: slack message send channel user post

User: "find all PDF files on my desktop from last week"
Keywords: file search filesystem pdf filter date modified path
"""

# Verbosity control
VERBOSE = True


def vprint(*args, **kwargs):
    if VERBOSE:
        print(*args, **kwargs)


def stable_hash(value: str) -> str:
    """Return deterministic md5 hex digest for a value."""
    return hashlib.md5(value.encode("utf-8")).hexdigest()


def stable_hash_percent(value: str) -> int:
    """Return deterministic bucket in [0, 99]."""
    return int(stable_hash(value), 16) % 100


def split_for_server(server_name: str) -> str:
    """Assign a server to train/val/test with deterministic 70/15/15 hashing."""
    bucket = stable_hash_percent(server_name)
    if bucket < SPLIT_THRESHOLDS[0]:
        return "train"
    if bucket < SPLIT_THRESHOLDS[1]:
        return "val"
    return "test"


def canonicalize_name(name: str, max_length: int = 128) -> str:
    """Convert a source name to a stable MCP-friendly identifier."""
    normalized = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(name).strip().lower())
    normalized = re.sub(r"_+", "_", normalized).strip("_-")
    return (normalized or "unnamed")[:max_length]


def unique_canonical_name(
    original: str,
    used: set[str],
    max_length: int = 128,
) -> str:
    """Canonicalize a name and add a stable suffix if needed."""
    base = canonicalize_name(original, max_length=max_length)
    if base not in used:
        used.add(base)
        return base

    suffix = "_" + stable_hash(original)[:8]
    candidate = base[: max_length - len(suffix)] + suffix
    counter = 2
    while candidate in used:
        extra = f"_{counter}"
        candidate = base[: max_length - len(suffix) - len(extra)] + suffix + extra
        counter += 1

    used.add(candidate)
    return candidate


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


def write_json(path: Path, data: Any) -> None:
    """Write pretty deterministic JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def load_project_env(path: Path = FINAL_EXPERIMENT_ROOT / ".env") -> None:
    """Load simple KEY=VALUE pairs from the project .env without overriding env vars."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def progress(iterable: Any, **kwargs: Any) -> Any:
    """Wrap an iterable in tqdm when available."""
    if tqdm is None:
        desc = kwargs.get("desc")
        if desc:
            print(desc)
        return iterable
    return tqdm(iterable, **kwargs)


def load_mcp_flow_rows(
    dataset_name: str,
    split: str,
    input_file: Path | None,
    max_source_rows: int | None = None,
) -> list[dict[str, Any]]:
    """Load MCP-Flow rows from a local JSON file or Hugging Face datasets."""
    if max_source_rows is not None and max_source_rows < 1:
        raise ValueError("--max-source-rows must be a positive integer")

    if input_file is not None:
        print(f"Loading MCP-Flow rows from {input_file}")
        data = load_json(input_file)
        if not isinstance(data, list):
            raise ValueError("Input file must contain a JSON list of MCP-Flow rows")
        if max_source_rows is not None:
            data = data[:max_source_rows]
        print(f"Loaded {len(data):,} rows")
        return data

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Install datasets or pass --input-file with MCP-Flow rows."
        ) from exc

    print(f"Loading dataset {dataset_name!r} split {split!r}")
    dataset = load_dataset(dataset_name, split=split)
    if max_source_rows is not None:
        dataset = dataset.select(range(min(max_source_rows, len(dataset))))
    rows = [dict(row) for row in progress(dataset, desc="Materializing rows", unit="row")]
    print(f"Loaded {len(rows):,} rows")
    return rows


def load_server_descriptions(path: Path | None) -> dict[str, str]:
    """Load optional MCP server descriptions keyed by original server name."""
    if path is None or not path.exists():
        print("No server description file found; using empty descriptions")
        return {}

    print(f"Loading server descriptions from {path}")
    data = load_json(path)
    descriptions = {}
    for item in data:
        name = item.get("name") or item.get("server_name")
        if name:
            descriptions[str(name)] = item.get("description", "") or ""
    print(f"Loaded {len(descriptions):,} server descriptions")
    return descriptions


def parse_tools(raw_tools: Any) -> list[dict[str, Any]]:
    """Parse the MCP-Flow tools column."""
    if isinstance(raw_tools, str):
        raw_tools = json.loads(raw_tools)
    if not isinstance(raw_tools, list):
        return []
    return raw_tools


def extract_tool_info(tool_obj: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    """Extract name, description, and JSON schema parameters from MCP-Flow tool objects."""
    func = tool_obj.get("function", tool_obj)
    name = func.get("name", "")
    description = func.get("description", "") or ""
    parameters = func.get("parameters", {}) or {}
    return str(name), str(description), parameters if isinstance(parameters, dict) else {}


def schema_type(schema: dict[str, Any]) -> str:
    """Return a compact parameter type string from a JSON schema fragment."""
    value = schema.get("type")
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        for item in value:
            if item != "null":
                return str(item)
    for union_key in ("anyOf", "oneOf"):
        for option in schema.get(union_key, []):
            if isinstance(option, dict):
                option_type = schema_type(option)
                if option_type != "unknown":
                    return option_type
    return "unknown"


def parameter_map(parameters: dict[str, Any]) -> dict[str, str]:
    """Convert a JSON schema parameter object to the canonical example format."""
    properties = parameters.get("properties", {})
    if not isinstance(properties, dict):
        return {}

    required = parameters.get("required", [])
    required_set = set(required if isinstance(required, list) else [])
    output = {}

    used_names: set[str] = set()
    for original_name, schema in sorted(properties.items()):
        param_name = unique_canonical_name(str(original_name), used_names, max_length=64)
        schema = schema if isinstance(schema, dict) else {}
        optional = str(original_name) not in required_set
        type_text = schema_type(schema)
        prefix = f"optional {type_text}" if optional else type_text
        description = schema.get("description") or schema.get("title") or str(original_name)
        output[param_name] = f"({prefix}) {description}"

    return output


def make_tool_record(
    canonical_tool_name: str,
    description: str,
    parameters: dict[str, Any],
) -> dict[str, Any]:
    """Create one canonical tool-library tool record."""
    return {
        "name": canonical_tool_name,
        "description": description,
        "parameter": parameter_map(parameters),
    }


def build_tool_library(
    rows: list[dict[str, Any]],
    server_descriptions: dict[str, str],
) -> dict[str, Any]:
    """Build only the canonical tool library and name mappings."""
    used_server_names: set[str] = set()
    original_to_canonical_server: dict[str, str] = {}
    canonical_to_original_server: dict[str, str] = {}

    server_tools: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    server_tool_name_maps: dict[str, dict[str, str]] = defaultdict(dict)
    canonical_to_original_tools: dict[str, dict[str, str]] = {}

    def get_server(original_server: str) -> str:
        if original_server not in original_to_canonical_server:
            canonical = unique_canonical_name(original_server, used_server_names)
            original_to_canonical_server[original_server] = canonical
            canonical_to_original_server[canonical] = original_server
        return original_to_canonical_server[original_server]

    def get_tool(
        canonical_server: str,
        original_tool: str,
        description: str,
        parameters: dict[str, Any],
    ) -> str:
        tool_map = server_tool_name_maps[canonical_server]
        if original_tool not in tool_map:
            used = set(tool_map.values())
            canonical_tool = unique_canonical_name(original_tool, used)
            tool_map[original_tool] = canonical_tool
            canonical_key = f"{canonical_server}/{canonical_tool}"
            canonical_to_original_tools[canonical_key] = {
                "server_name": canonical_to_original_server[canonical_server],
                "tool_name": original_tool,
            }
            server_tools[canonical_server][canonical_tool] = make_tool_record(
                canonical_tool,
                description,
                parameters,
            )
        return tool_map[original_tool]

    print(f"Building canonical tool library from {len(rows):,} MCP-Flow rows")
    for row in progress(rows, desc="Building tool library", unit="row"):
        original_server = str(row.get("server_name") or "__unknown_server__")
        canonical_server = get_server(original_server)

        for tool_obj in parse_tools(row.get("tools", [])):
            original_tool, description, parameters = extract_tool_info(tool_obj)
            if original_tool:
                get_tool(canonical_server, original_tool, description, parameters)

        target_original_tool = str(row.get("tool_name", ""))
        if target_original_tool:
            get_tool(canonical_server, target_original_tool, "", {})

    canonical_library = []
    for canonical_server in sorted(server_tools):
        original_server = canonical_to_original_server[canonical_server]
        canonical_library.append(
            {
                "name": canonical_server,
                "description": server_descriptions.get(original_server, ""),
                "tools": [
                    server_tools[canonical_server][tool_name]
                    for tool_name in sorted(server_tools[canonical_server])
                ],
            }
        )

    mappings = {
        "original_to_canonical_server": original_to_canonical_server,
        "canonical_to_original_server": canonical_to_original_server,
        "server_splits": {
            canonical_server: split_for_server(original_server)
            for canonical_server, original_server in canonical_to_original_server.items()
        },
        "original_to_canonical_tool": {
            canonical_server: dict(sorted(tool_map.items()))
            for canonical_server, tool_map in sorted(server_tool_name_maps.items())
        },
        "canonical_to_original_tool": canonical_to_original_tools,
    }

    return {
        "tool_library": canonical_library,
        "mappings": mappings,
    }


def tool_refs_by_split_and_server(
    tool_library: list[dict[str, Any]],
    mappings: dict[str, Any],
) -> dict[str, dict[str, list[dict[str, str]]]]:
    """Build split -> server -> tool refs from canonical artifacts."""
    server_splits = server_splits_from_mappings(mappings)
    refs: dict[str, dict[str, list[dict[str, str]]]] = {
        split: defaultdict(list) for split in SPLITS
    }
    for server in tool_library:
        server_name = server["name"]
        split = server_splits[server_name]
        for tool in server.get("tools", []):
            refs[split][server_name].append(
                {"server_name": server_name, "tool_name": tool["name"]}
            )

    return {
        split: {
            server_name: sorted(tools, key=lambda ref: ref["tool_name"])
            for server_name, tools in by_server.items()
        }
        for split, by_server in refs.items()
    }


def server_splits_from_mappings(mappings: dict[str, Any]) -> dict[str, str]:
    """Read or derive canonical server split assignments from mappings."""
    server_splits = mappings.get("server_splits")
    if server_splits:
        return server_splits

    canonical_to_original = mappings.get("canonical_to_original_server", {})
    if not canonical_to_original:
        raise KeyError(
            "Mappings file is missing both server_splits and canonical_to_original_server. "
            "Regenerate the library with build-library."
        )

    return {
        canonical_server: split_for_server(original_server)
        for canonical_server, original_server in canonical_to_original.items()
    }


def deterministic_sample(items: list[Any], sample_size: int, salt: str) -> list[Any]:
    """Sample items deterministically without sorting the full candidate pool."""
    if sample_size <= 0 or not items:
        return []
    if sample_size >= len(items):
        items = list(items)
        random.Random(stable_hash(salt)).shuffle(items)
        return items
    rng = random.Random(stable_hash(salt))
    return rng.sample(items, sample_size)


def resolve_target_ref(
    row: dict[str, Any],
    mappings: dict[str, Any],
) -> dict[str, str] | None:
    """Resolve an MCP-Flow row target to a canonical tool reference."""
    original_server = str(row.get("server_name") or "__unknown_server__")
    original_tool = str(row.get("tool_name", ""))
    if not original_tool:
        return None

    canonical_server = mappings["original_to_canonical_server"].get(original_server)
    if not canonical_server:
        return None

    canonical_tool = mappings["original_to_canonical_tool"].get(canonical_server, {}).get(
        original_tool
    )
    if not canonical_tool:
        return None

    return {"server_name": canonical_server, "tool_name": canonical_tool}


def select_ordered_distractors(
    *,
    target: dict[str, str],
    split: str,
    max_distractor_count: int,
    same_server_distractors: int,
    refs_by_split: dict[str, dict[str, list[dict[str, str]]]],
    salt: str,
) -> list[dict[str, str]]:
    """Select one deterministic distractor ordering for all requested pool sizes."""
    server_name = target["server_name"]
    target_key = (target["server_name"], target["tool_name"])
    by_server = refs_by_split[split]

    same_server_candidates = [
        ref
        for ref in by_server.get(server_name, [])
        if (ref["server_name"], ref["tool_name"]) != target_key
    ]
    other_server_candidates = [
        ref
        for candidate_server, refs in by_server.items()
        if candidate_server != server_name
        for ref in refs
    ]

    same_count = min(
        same_server_distractors,
        max_distractor_count,
        len(same_server_candidates),
    )
    selected = deterministic_sample(same_server_candidates, same_count, salt + ":same")

    remaining = max_distractor_count - len(selected)
    selected.extend(
        deterministic_sample(other_server_candidates, remaining, salt + ":other")
    )

    if len(selected) < max_distractor_count:
        selected_keys = {(ref["server_name"], ref["tool_name"]) for ref in selected}
        extra_same = [
            ref
            for ref in deterministic_sample(
                same_server_candidates,
                len(same_server_candidates),
                salt + ":same-extra",
            )
            if (ref["server_name"], ref["tool_name"]) not in selected_keys
        ]
        selected.extend(extra_same[: max_distractor_count - len(selected)])

    return selected


def make_case_candidate(
    *,
    row: dict[str, Any],
    row_index: int,
    target: dict[str, str],
    split: str,
    distractor_count: int,
    ordered_distractors: list[dict[str, str]],
) -> dict[str, Any] | None:
    """Create one case candidate if enough distractors exist."""
    if len(ordered_distractors) < distractor_count:
        return None

    distractors = ordered_distractors[:distractor_count]
    salt = f"{row_index}:{row.get('instruction', '')}:{distractor_count}"
    case_hash = stable_hash(f"{split}:{salt}:{target['server_name']}:{target['tool_name']}")[:12]
    return {
        "id": f"{split}-d{distractor_count}-{case_hash}",
        "query": str(row.get("instruction", "")),
        "target": target,
        "distractors": distractors,
        "metadata": {
            "distractor_count": distractor_count,
            "same_server_distractor_count": sum(
                1 for ref in distractors if ref["server_name"] == target["server_name"]
            ),
            "source_row_index": row_index,
        },
    }


def generate_split_cases(
    *,
    rows: list[dict[str, Any]],
    tool_library: list[dict[str, Any]],
    mappings: dict[str, Any],
    distractor_counts: list[int],
    same_server_distractors: int,
    max_cases_per_distractor_count: int | None = None,
) -> dict[str, dict[int, list[dict[str, Any]]]]:
    """Generate train/val/test retrieval cases by distractor count."""
    print(
        "Generating split cases "
        f"for distractor counts {distractor_counts} "
        f"with up to {same_server_distractors} same-server distractors"
    )
    refs_by_split = tool_refs_by_split_and_server(tool_library, mappings)
    server_splits = server_splits_from_mappings(mappings)
    max_distractor_count = max(distractor_counts) if distractor_counts else 0
    cases_by_split_and_pool: dict[str, dict[int, list[dict[str, Any]]]] = {
        split: {count: [] for count in distractor_counts} for split in SPLITS
    }

    for row_index, row in progress(
        enumerate(rows),
        total=len(rows),
        desc="Generating case candidates",
        unit="row",
    ):
        target = resolve_target_ref(row, mappings)
        if target is None:
            continue

        split = server_splits[target["server_name"]]
        salt = (
            f"{row_index}:{row.get('instruction', '')}:"
            f"{target['server_name']}:{target['tool_name']}"
        )
        ordered_distractors = select_ordered_distractors(
            target=target,
            split=split,
            max_distractor_count=max_distractor_count,
            same_server_distractors=same_server_distractors,
            refs_by_split=refs_by_split,
            salt=salt,
        )
        for distractor_count in distractor_counts:
            candidate = make_case_candidate(
                row=row,
                row_index=row_index,
                target=target,
                split=split,
                distractor_count=distractor_count,
                ordered_distractors=ordered_distractors,
            )
            if candidate is not None:
                cases_by_split_and_pool[split][distractor_count].append(candidate)

    print("Candidate counts before optional per-pool caps:")
    for split in SPLITS:
        counts = {
            count: len(cases)
            for count, cases in sorted(cases_by_split_and_pool[split].items())
        }
        print(f"  {split}: {counts}")

    output: dict[str, dict[int, list[dict[str, Any]]]] = {}
    for split, by_pool in cases_by_split_and_pool.items():
        output[split] = {}
        for distractor_count, split_cases in by_pool.items():
            ordered = sorted(split_cases, key=lambda case: case["id"])
            if max_cases_per_distractor_count is not None:
                ordered = ordered[:max_cases_per_distractor_count]
            output[split][distractor_count] = ordered

    print("Case counts after optional per-pool caps:")
    for split in SPLITS:
        counts = {
            count: len(cases)
            for count, cases in sorted(output[split].items())
        }
        print(f"  {split}: {counts}")
    return output


def target_case_files(
    output_dir: Path,
    cases: dict[str, dict[int, list[dict[str, Any]]]],
) -> list[Path]:
    """Return pool case files targeted by this generation run."""
    files = []
    for split, by_pool in cases.items():
        for distractor_count in by_pool:
            files.append(output_dir / split / f"pool_{distractor_count}_cases.json")
    return sorted(files)


def confirm_overwrite_cases(target_files: list[Path], yes: bool) -> None:
    """Require explicit confirmation before overwriting generated case JSON files."""
    existing_case_files = [path for path in target_files if path.exists()]
    if not existing_case_files:
        return
    if yes:
        return

    files = "\n".join(f"  - {path}" for path in existing_case_files)
    print(f"Existing generated case files will be overwritten:\n{files}")
    response = input("Type 'yes' to overwrite only the listed pool case files: ")
    if response != "yes":
        raise SystemExit("Aborted without overwriting cases.")


def write_library_artifacts(
    library_artifacts: dict[str, Any],
    output_dir: Path,
    config: dict[str, Any],
) -> None:
    """Write canonical library, mappings, and library manifest."""
    tool_library = library_artifacts["tool_library"]
    mappings = library_artifacts["mappings"]
    print(f"Writing library artifacts to {output_dir}")
    write_json(output_dir / "canonical_tool_library.json", tool_library)
    write_json(output_dir / "mappings" / "tool_name_mappings.json", mappings)

    tool_count = sum(len(server["tools"]) for server in tool_library)
    split_server_counts = {
        split: sum(
            1
            for server_split in mappings["server_splits"].values()
            if server_split == split
        )
        for split in SPLITS
    }
    manifest = {
        "config": config,
        "counts": {
            "servers": len(tool_library),
            "tools": tool_count,
            "servers_by_split": split_server_counts,
        },
        "files": {
            "tool_library": "canonical_tool_library.json",
            "mappings": "mappings/tool_name_mappings.json",
        },
    }
    write_json(output_dir / "library_manifest.json", manifest)
    write_combined_manifest(output_dir)


def normalize_bm25_keywords(text: str) -> str:
    """Normalize LLM output into a single space-separated keyword string."""
    return " ".join(text.strip().split())


def sanitize_custom_id(value: str) -> str:
    """Sanitize a custom_id to meet batch API requirements."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", value).strip("_-")
    if not cleaned:
        cleaned = stable_hash(value)[:32]
    return cleaned[:64]


def iter_case_entries(
    cases: dict[str, dict[int, list[dict[str, Any]]]],
) -> list[dict[str, Any]]:
    """Flatten split/pool cases into a list with metadata."""
    entries: list[dict[str, Any]] = []
    for split, by_pool in cases.items():
        for distractor_count, pool_cases in by_pool.items():
            for case in pool_cases:
                entries.append(
                    {
                        "id": case["id"],
                        "case_id": case["id"],
                        "query": case.get("query", ""),
                        "split": split,
                        "distractor_count": distractor_count,
                        "source_row_index": case.get("metadata", {}).get("source_row_index"),
                        "target": case.get("target", {}),
                        "target_key": case_target_key(case.get("target", {})),
                    }
                )
    return entries


def select_bm25_keyword_entries(
    cases: dict[str, dict[int, list[dict[str, Any]]]],
    existing_ids: set[str],
    limit: int | None = None,
    even_splits: bool = False,
    splits: set[str] | None = None,
    pool_counts: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Select case entries for BM25 keyword generation."""
    if limit is not None and limit < 1:
        raise ValueError("BM25 keyword limit must be at least 1")
    if even_splits and limit is None:
        raise ValueError("--even-splits requires --bm25-keyword-limit")

    if not even_splits:
        entries = [
            entry
            for entry in iter_case_entries(cases)
            if entry["id"] not in existing_ids
            and (splits is None or entry["split"] in splits)
            and (pool_counts is None or int(entry["distractor_count"]) in pool_counts)
        ]
        return entries[:limit] if limit is not None else entries

    entries: list[dict[str, Any]] = []
    for split, by_pool in cases.items():
        if splits is not None and split not in splits:
            continue
        for distractor_count, pool_cases in by_pool.items():
            if pool_counts is not None and distractor_count not in pool_counts:
                continue
            selected_for_pool = 0
            for case in pool_cases:
                if case["id"] in existing_ids:
                    continue
                entries.append(
                    {
                        "id": case["id"],
                        "case_id": case["id"],
                        "query": case.get("query", ""),
                        "split": split,
                        "distractor_count": distractor_count,
                        "source_row_index": case.get("metadata", {}).get("source_row_index"),
                        "target": case.get("target", {}),
                        "target_key": case_target_key(case.get("target", {})),
                    }
                )
                selected_for_pool += 1
                if selected_for_pool >= limit:
                    break
    return entries


def case_target_key(target: dict[str, Any]) -> str:
    """Return the canonical server/tool key for a case target."""
    server_name = target.get("server_name", "")
    tool_name = target.get("tool_name", "")
    return f"{server_name}/{tool_name}"


def load_existing_keyword_ids(output_path: Path) -> set[str]:
    """Load already-generated keyword entries to avoid rework."""
    if not output_path.exists():
        return set()
    existing_ids: set[str] = set()
    with output_path.open("r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            record_id = record.get("id")
            if record_id:
                existing_ids.add(str(record_id))
    vprint(f"Loaded {len(existing_ids)} existing BM25 keyword ids from {output_path}")
    return existing_ids

    # NOTE: this return is intentionally simple; vprint is called by the caller when useful


def describe_bm25_entry_counts(entries: list[dict[str, Any]]) -> dict[str, dict[int, int]]:
    """Return selected BM25 entry counts by split and pool."""
    counts: dict[str, dict[int, int]] = {}
    for entry in entries:
        split = str(entry["split"])
        distractor_count = int(entry["distractor_count"])
        counts.setdefault(split, {})
        counts[split][distractor_count] = counts[split].get(distractor_count, 0) + 1
    return counts


def confirm_bm25_keyword_generation(entries: list[dict[str, Any]], yes: bool) -> None:
    """Require confirmation before submitting an even split BM25 keyword batch."""
    total = len(entries)
    print(f"BM25 keyword generation will submit {total} case queries.")
    for split, by_pool in describe_bm25_entry_counts(entries).items():
        formatted_counts = {
            count: by_pool[count]
            for count in sorted(by_pool)
        }
        print(f"  {split}: {formatted_counts}")
    if yes:
        return

    response = input("Type 'yes' to submit these BM25 keyword requests: ")
    if response != "yes":
        raise SystemExit("Aborted without generating BM25 keywords.")


def load_cases_from_output_dir(output_dir: Path) -> dict[str, dict[int, list[dict[str, Any]]]]:
    """Load existing split/pool cases from the output directory."""
    manifest_path = output_dir / "cases_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing cases manifest at {manifest_path}")

    manifest = load_json(manifest_path)
    files = manifest.get("files", {})
    cases: dict[str, dict[int, list[dict[str, Any]]]] = {}
    for split, by_pool in files.items():
        if split not in SPLITS or not isinstance(by_pool, dict):
            continue
        cases[split] = {}
        for distractor_count_str, rel_path in by_pool.items():
            case_path = output_dir / rel_path
            cases[split][int(distractor_count_str)] = load_json(case_path)
    total = sum(len(pool) for by_pool in cases.values() for pool in by_pool.values())
    vprint(f"Loaded cases from {manifest_path}: splits={list(cases.keys())}, total_cases={total}")
    return cases


def load_selected_cases_from_output_dir(
    output_dir: Path,
    splits: list[str] | None = None,
    pool_counts: list[int] | None = None,
    per_pool_limit: int | None = None,
) -> dict[str, dict[int, list[dict[str, Any]]]]:
    """Load explicit split/pool case files from the output directory."""
    if splits is None and pool_counts is None and per_pool_limit is None:
        return load_cases_from_output_dir(output_dir)

    selected_splits = splits or list(SPLITS)
    if pool_counts is None:
        discovered_pool_counts: set[int] = set()
        for split in selected_splits:
            split_dir = output_dir / split
            if not split_dir.exists():
                continue
            for path in split_dir.glob("pool_*_cases.json"):
                try:
                    discovered_pool_counts.add(int(path.name.removeprefix("pool_").removesuffix("_cases.json")))
                except ValueError:
                    continue
        selected_pool_counts = sorted(discovered_pool_counts)
    else:
        selected_pool_counts = pool_counts

    cases: dict[str, dict[int, list[dict[str, Any]]]] = {}
    for split in selected_splits:
        cases[split] = {}
        for pool_count in selected_pool_counts:
            case_path = output_dir / split / f"pool_{pool_count}_cases.json"
            if not case_path.exists():
                raise FileNotFoundError(f"Missing pool case file: {case_path}")
            cases[split][pool_count] = load_json_array_sample(case_path, per_pool_limit)

    total = sum(len(pool) for by_pool in cases.values() for pool in by_pool.values())
    vprint(
        f"Loaded selected cases from {output_dir}: "
        f"splits={selected_splits}, pool_counts={selected_pool_counts}, total_cases={total}"
    )
    return cases


def update_cases_manifest_with_bm25(
    output_dir: Path,
    keyword_path: Path,
    keyword_config: dict[str, Any],
) -> None:
    """Update cases_manifest.json and manifest.json with BM25 keyword metadata."""
    manifest_path = output_dir / "cases_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing cases manifest at {manifest_path}")

    manifest = load_json(manifest_path)
    manifest.setdefault("config", {})["bm25_keywords"] = keyword_config
    manifest.setdefault("files", {})["bm25_queries"] = str(keyword_path.relative_to(output_dir))
    write_json(manifest_path, manifest)
    write_combined_manifest(output_dir)


def extract_message_text(message: Any) -> str:
    """Extract text blocks from a message object or dict."""
    content = message.get("content", []) if isinstance(message, dict) else getattr(message, "content", [])
    text_blocks: list[str] = []
    for block in content:
        if isinstance(block, dict):
            if "text" in block:
                text_blocks.append(str(block["text"]))
        else:
            text_value = getattr(block, "text", None)
            if text_value is not None:
                text_blocks.append(str(text_value))
    return normalize_bm25_keywords(" ".join(text_blocks))


def jsonl_size_bytes(record: dict[str, Any]) -> int:
    """Return the serialized JSONL byte size for a record."""
    return len(json.dumps(record, separators=(",", ":")).encode("utf-8")) + 1


def iter_batch_chunks(
    requests: list[dict[str, Any]],
    max_requests: int,
    max_bytes: int,
):
    """Yield Message Batch request chunks bounded by request count and bytes."""
    if max_requests < 1:
        raise ValueError("Batch size must be at least 1")
    if max_requests > ANTHROPIC_MAX_BATCH_REQUESTS:
        raise ValueError(
            f"Batch size cannot exceed Anthropic's {ANTHROPIC_MAX_BATCH_REQUESTS:,} request limit"
        )
    if max_bytes < 1:
        raise ValueError("Batch byte limit must be at least 1")
    if max_bytes > ANTHROPIC_MAX_BATCH_BYTES:
        raise ValueError(
            f"Batch byte limit cannot exceed Anthropic's {ANTHROPIC_MAX_BATCH_BYTES:,} byte limit"
        )

    chunk: list[dict[str, Any]] = []
    chunk_bytes = 0
    for request in requests:
        request_bytes = jsonl_size_bytes(request)
        if request_bytes > max_bytes:
            custom_id = request.get("custom_id", "<unknown>")
            raise ValueError(f"Single batch request {custom_id} exceeds the configured byte limit")
        if chunk and (len(chunk) >= max_requests or chunk_bytes + request_bytes > max_bytes):
            yield chunk
            chunk = []
            chunk_bytes = 0
        chunk.append(request)
        chunk_bytes += request_bytes
    if chunk:
        yield chunk


def extract_batch_error_message(error: Any) -> str:
    """Extract a readable Anthropic batch error message."""
    if error is None:
        return ""
    if isinstance(error, dict):
        nested_error = error.get("error")
        message = error.get("message")
        error_type = error.get("type")
    else:
        nested_error = getattr(error, "error", None)
        message = getattr(error, "message", None)
        error_type = getattr(error, "type", None)

    parts = []
    if error_type:
        parts.append(str(error_type))
    if message:
        parts.append(str(message))
    nested_message = extract_batch_error_message(nested_error)
    if nested_message:
        parts.append(nested_message)
    return ": ".join(parts)


def generate_bm25_keywords_for_cases(
    cases: dict[str, dict[int, list[dict[str, Any]]]],
    output_path: Path,
    model: str,
    max_tokens: int,
    batch_size: int,
    poll_seconds: int,
    max_batch_bytes: int = DEFAULT_BM25_BATCH_BYTES,
    limit: int | None = None,
    even_splits: bool = False,
    confirm_even_splits: bool = False,
    splits: list[str] | None = None,
    pool_counts: list[int] | None = None,
) -> None:
    """Generate BM25 keyword strings for each case query using batch processing."""
    try:
        import anthropic
    except ImportError as exc:
        raise RuntimeError("Install anthropic to generate BM25 keywords.") from exc

    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise RuntimeError("ANTHROPIC_API_KEY is required to generate BM25 keywords.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    existing_ids = load_existing_keyword_ids(output_path)
    entries = select_bm25_keyword_entries(
        cases,
        existing_ids,
        limit=limit,
        even_splits=even_splits,
        splits=set(splits) if splits is not None else None,
        pool_counts=set(pool_counts) if pool_counts is not None else None,
    )
    if not entries:
        vprint("All BM25 keyword entries already exist; skipping generation.")
        return
    if even_splits:
        confirm_bm25_keyword_generation(entries, yes=not confirm_even_splits)

    vprint(f"Preparing to generate BM25 keywords: {len(entries)} entries (skipping {len(existing_ids)} existing)")

    client = anthropic.Anthropic()
    pending = []
    custom_id_map: dict[str, dict[str, Any]] = {}
    for entry in entries:
        custom_id = sanitize_custom_id(entry["id"])
        if custom_id in custom_id_map:
            custom_id = sanitize_custom_id(f"{entry['id']}-{stable_hash(entry['id'])[:8]}")
        params = {
            "model": model,
            "max_tokens": max_tokens,
            "system": [
                {
                    "type": "text",
                    "text": KEYWORD_EXTRACTION_SYSTEM,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            "messages": [{"role": "user", "content": entry["query"]}],
        }
        pending.append({"custom_id": custom_id, "params": params})
        custom_id_map[custom_id] = entry

    submitted_count = 0
    for chunk in iter_batch_chunks(pending, max_requests=batch_size, max_bytes=max_batch_bytes):
        start = submitted_count
        submitted_count += len(chunk)
        vprint(
            f"Submitting batch with {len(chunk)} requests "
            f"(items {start}-{submitted_count-1})"
        )
        batch = client.messages.batches.create(requests=chunk)
        batch_id = batch.id if hasattr(batch, "id") else batch["id"]
        vprint(f"Submitted batch {batch_id}")
        while True:
            status = client.messages.batches.retrieve(batch_id)
            processing_status = status.processing_status if hasattr(status, "processing_status") else status.get("processing_status")
            if processing_status == "ended":
                break
            vprint(f"Batch {batch_id} status: {processing_status}. Waiting {poll_seconds}s...")
            time.sleep(poll_seconds)

        with output_path.open("a") as f:
            for result in client.messages.batches.results(batch_id):
                custom_id = result.custom_id if hasattr(result, "custom_id") else result.get("custom_id")
                result_obj = result.result if hasattr(result, "result") else result.get("result")
                result_type = result_obj.type if hasattr(result_obj, "type") else result_obj.get("type")
                if result_type != "succeeded":
                    error = result_obj.error if hasattr(result_obj, "error") else result_obj.get("error")
                    error_message = extract_batch_error_message(error)
                    suffix = f": {error_message}" if error_message else ""
                    vprint(f"Keyword batch result {custom_id} failed: {result_type}{suffix}")
                    continue

                message = result_obj.message if hasattr(result_obj, "message") else result_obj.get("message")
                keywords = extract_message_text(message)
                entry = custom_id_map.get(custom_id)
                if not entry:
                    continue

                record = {
                    "id": entry["id"],
                    "case_id": entry["case_id"],
                    "split": entry["split"],
                    "distractor_count": entry["distractor_count"],
                    "source_row_index": entry["source_row_index"],
                    "target": entry["target"],
                    "target_key": entry["target_key"],
                    "query": entry["query"],
                    "bm25_query": keywords,
                }
                f.write(json.dumps(record, separators=(",", ":")) + "\n")
                vprint(f"Wrote BM25 keywords for {entry['id']}: {keywords}")


def write_case_artifacts(
    cases: dict[str, dict[int, list[dict[str, Any]]]],
    output_dir: Path,
    config: dict[str, Any],
    yes: bool,
    generate_bm25_keywords: bool = False,
    keyword_output_path: Path | None = None,
    keyword_model: str = "claude-haiku-4-5-20251001",
    keyword_max_tokens: int = 100,
    keyword_batch_size: int = ANTHROPIC_MAX_BATCH_REQUESTS,
    keyword_poll_seconds: int = 30,
    keyword_max_batch_bytes: int = DEFAULT_BM25_BATCH_BYTES,
    keyword_limit: int | None = None,
    keyword_even_splits: bool = False,
    confirm_even_splits: bool = False,
    keyword_splits: list[str] | None = None,
    keyword_pool_counts: list[int] | None = None,
) -> None:
    """Write train/val/test cases after overwrite confirmation."""
    target_files = target_case_files(output_dir, cases)
    confirm_overwrite_cases(target_files, yes)
    for split in SPLITS:
        split_dir = output_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
    for path in target_files:
        if path.exists():
            path.unlink()

    print(f"Writing case artifacts under {output_dir}/{{train,val,test}}")
    count_breakdown = {
        split: {
            str(count): len(pool_cases)
            for count, pool_cases in sorted(by_pool.items())
        }
        for split, by_pool in cases.items()
    }
    files = {}
    for split, by_pool in progress(cases.items(), desc="Writing splits", unit="split"):
        files[split] = {}
        for distractor_count, pool_cases in progress(
            sorted(by_pool.items()),
            desc=f"Writing {split}",
            unit="pool",
            leave=False,
        ):
            relative_path = Path(split) / f"pool_{distractor_count}_cases.json"
            write_json(output_dir / relative_path, pool_cases)
            files[split][str(distractor_count)] = str(relative_path)

    manifest = {
        "config": config,
        "counts": {
            "cases": {
                split: sum(len(pool_cases) for pool_cases in by_pool.values())
                for split, by_pool in cases.items()
            },
            "cases_by_distractor_count": count_breakdown,
        },
        "files": files,
    }
    if generate_bm25_keywords:
        keyword_path = keyword_output_path or (output_dir / "bm25_queries.jsonl")
        vprint(f"Starting BM25 keyword generation to {keyword_path} (model={keyword_model}, batch_size={keyword_batch_size})")
        generate_bm25_keywords_for_cases(
            cases=cases,
            output_path=keyword_path,
            model=keyword_model,
            max_tokens=keyword_max_tokens,
            batch_size=keyword_batch_size,
            poll_seconds=keyword_poll_seconds,
            max_batch_bytes=keyword_max_batch_bytes,
            limit=keyword_limit,
            even_splits=keyword_even_splits,
            confirm_even_splits=confirm_even_splits,
            splits=keyword_splits,
            pool_counts=keyword_pool_counts,
        )
        manifest["files"]["bm25_queries"] = str(keyword_path.relative_to(output_dir))
    write_json(output_dir / "cases_manifest.json", manifest)
    write_combined_manifest(output_dir)


def write_combined_manifest(output_dir: Path) -> None:
    """Write a compatibility manifest combining available library/case manifests."""
    print(f"Writing combined manifest to {output_dir / 'manifest.json'}")
    manifest: dict[str, Any] = {"files": {}}
    library_manifest_path = output_dir / "library_manifest.json"
    cases_manifest_path = output_dir / "cases_manifest.json"

    if library_manifest_path.exists():
        library_manifest = load_json(library_manifest_path)
        manifest["library"] = library_manifest
        manifest["files"].update(library_manifest.get("files", {}))

    if cases_manifest_path.exists():
        cases_manifest = load_json(cases_manifest_path)
        manifest["cases"] = cases_manifest
        manifest["files"].update(cases_manifest.get("files", {}))

    write_json(output_dir / "manifest.json", manifest)


def positive_ints(values: list[str]) -> list[int]:
    """Parse a list of positive integer strings."""
    parsed = [int(value) for value in values]
    if any(value < 0 for value in parsed):
        raise argparse.ArgumentTypeError("Distractor counts must be non-negative integers")
    return sorted(set(parsed))


def valid_splits(values: list[str] | None) -> list[str] | None:
    """Validate split names from CLI arguments."""
    if values is None:
        return None
    invalid = [value for value in values if value not in SPLITS]
    if invalid:
        raise argparse.ArgumentTypeError(f"Invalid split(s): {invalid}. Expected one or more of {SPLITS}.")
    return values


def add_source_args(parser: argparse.ArgumentParser) -> None:
    """Add MCP-Flow source arguments."""
    parser.add_argument("--dataset-name", default="wwh0411/MCP-Flow")
    parser.add_argument("--split", default="test")
    parser.add_argument("--input-file", type=Path, default=None)
    parser.add_argument(
        "--max-source-rows",
        type=int,
        default=None,
        help="Maximum number of MCP-Flow rows to consider from the source.",
    )


def add_artifact_args(parser: argparse.ArgumentParser) -> None:
    """Add common output artifact arguments."""
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Output artifact directory. Defaults to data/generated, or "
            "data/bm25_<max-source-rows> for BM25-generating build-all runs."
        ),
    )


def add_bm25_keyword_args(parser: argparse.ArgumentParser) -> None:
    """Add BM25 keyword generation arguments."""
    parser.add_argument(
        "--bm25-keyword-output",
        type=Path,
        default=None,
        help="Optional output path for BM25 keyword JSONL (defaults to bm25_queries.jsonl).",
    )
    parser.add_argument(
        "--bm25-keyword-model",
        default="claude-haiku-4-5-20251001",
        help="Claude model name for BM25 keyword extraction.",
    )
    parser.add_argument(
        "--bm25-keyword-max-tokens",
        type=int,
        default=100,
        help="Max output tokens for keyword extraction.",
    )
    parser.add_argument(
        "--bm25-keyword-batch-size",
        type=int,
        default=ANTHROPIC_MAX_BATCH_REQUESTS,
        help="Maximum requests per Claude message batch.",
    )
    parser.add_argument(
        "--bm25-keyword-max-batch-bytes",
        type=int,
        default=DEFAULT_BM25_BATCH_BYTES,
        help="Maximum serialized bytes per Claude message batch.",
    )
    parser.add_argument(
        "--bm25-keyword-poll-seconds",
        type=int,
        default=30,
        help="Polling interval for batch completion.",
    )
    parser.add_argument(
        "--bm25-keyword-limit",
        type=int,
        default=None,
        help="Maximum number of missing BM25 keyword queries to generate.",
    )
    parser.add_argument(
        "--even-splits",
        action="store_true",
        help=(
            "Use --bm25-keyword-limit as a per split/pool cap instead of a global cap, "
            "and confirm the total before submitting requests."
        ),
    )
    parser.add_argument(
        "--bm25-keyword-splits",
        nargs="+",
        default=None,
        help="Optional split names to load for BM25 keyword generation, e.g. train val test.",
    )
    parser.add_argument(
        "--bm25-keyword-pool-counts",
        nargs="+",
        default=None,
        help="Optional pool counts to load for BM25 keyword generation, e.g. 50 250 1000.",
    )


def add_case_generation_args(parser: argparse.ArgumentParser) -> None:
    """Add case generation arguments."""
    parser.add_argument(
        "--same-server-distractors",
        type=int,
        default=0,
        help="Requested distractors from the target MCP server. Maxes out if unavailable.",
    )
    parser.add_argument(
        "--distractor-counts",
        nargs="+",
        default=["9", "49", "249"],
        help=(
            "Distractor counts to generate independently within every split. "
            "Example: --distractor-counts 9 49 249"
        ),
    )
    parser.add_argument(
        "--max-cases-per-distractor-count",
        type=int,
        default=None,
        help="Optional cap per split and distractor count.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Overwrite existing pool case files without interactive confirmation.",
    )
    parser.add_argument(
        "--generate-bm25-keywords",
        action="store_true",
        help="Generate BM25 keyword queries for each case using Claude Haiku.",
    )
    add_bm25_keyword_args(parser)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    library_parser = subparsers.add_parser(
        "build-library",
        help="Build canonical tool library and name mappings only.",
    )
    add_source_args(library_parser)
    add_artifact_args(library_parser)
    library_parser.add_argument(
        "--server-info-file",
        type=Path,
        default=MCP_TOOLS_ROOT / "mcp-flow/mcp-flow-data/server_info_with_description_v3.json",
    )
    

    case_parser = subparsers.add_parser(
        "generate-cases",
        help="Generate train/val/test cases from an existing canonical tool library.",
    )
    add_source_args(case_parser)
    add_artifact_args(case_parser)
    case_parser.add_argument(
        "--tool-library-file",
        type=Path,
        default=FINAL_EXPERIMENT_ROOT / "data/generated/canonical_tool_library.json",
    )
    case_parser.add_argument(
        "--mappings-file",
        type=Path,
        default=FINAL_EXPERIMENT_ROOT / "data/generated/mappings/tool_name_mappings.json",
    )
    add_case_generation_args(case_parser)

    bm25_parser = subparsers.add_parser(
        "generate-bm25-keywords",
        help="Generate BM25 keyword queries from existing case files.",
    )
    add_artifact_args(bm25_parser)
    add_bm25_keyword_args(bm25_parser)

    all_parser = subparsers.add_parser(
        "build-all",
        help="Build library artifacts and then generate train/val/test cases.",
    )
    add_source_args(all_parser)
    add_artifact_args(all_parser)
    all_parser.add_argument(
        "--server-info-file",
        type=Path,
        default=MCP_TOOLS_ROOT / "mcp-flow/mcp-flow-data/server_info_with_description_v3.json",
    )
    add_case_generation_args(all_parser)

    return parser


def load_case_inputs(
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Load source rows, canonical tool library, and mappings for split generation."""
    rows = load_mcp_flow_rows(
        args.dataset_name,
        args.split,
        args.input_file,
        args.max_source_rows,
    )
    tool_library = load_json(args.tool_library_file)
    mappings = load_json(args.mappings_file)
    return rows, tool_library, mappings


def run_build_library(args: argparse.Namespace) -> None:
    """Run canonical library build."""
    rows = load_mcp_flow_rows(
        args.dataset_name,
        args.split,
        args.input_file,
        args.max_source_rows,
    )
    server_descriptions = load_server_descriptions(args.server_info_file)
    library_artifacts = build_tool_library(rows, server_descriptions)
    config = {
        "dataset_name": args.dataset_name,
        "split": args.split,
        "input_file": str(args.input_file) if args.input_file else None,
        "max_source_rows": args.max_source_rows,
        "source_rows_loaded": len(rows),
        "server_info_file": str(args.server_info_file),
        "split_method": "md5(original_server_name) % 100; train <70, val <85, else test",
    }
    write_library_artifacts(library_artifacts, args.output_dir, config)
    print(json.dumps(load_json(args.output_dir / "library_manifest.json")["counts"], indent=2))


def run_generate_cases(
    args: argparse.Namespace,
    rows: list[dict[str, Any]] | None = None,
    tool_library: list[dict[str, Any]] | None = None,
    mappings: dict[str, Any] | None = None,
) -> None:
    """Run case generation."""
    if rows is None or tool_library is None or mappings is None:
        rows, tool_library, mappings = load_case_inputs(args)

    distractor_counts = positive_ints(args.distractor_counts)
    keyword_splits = valid_splits(args.bm25_keyword_splits)
    keyword_pool_counts = positive_ints(args.bm25_keyword_pool_counts) if args.bm25_keyword_pool_counts else None
    if args.same_server_distractors < 0:
        raise ValueError("--same-server-distractors must be non-negative")

    cases = generate_split_cases(
        rows=rows,
        tool_library=tool_library,
        mappings=mappings,
        distractor_counts=distractor_counts,
        same_server_distractors=args.same_server_distractors,
        max_cases_per_distractor_count=args.max_cases_per_distractor_count,
    )
    config = {
        "dataset_name": args.dataset_name,
        "split": args.split,
        "input_file": str(args.input_file) if args.input_file else None,
        "max_source_rows": args.max_source_rows,
        "source_rows_loaded": len(rows),
        "distractor_counts": distractor_counts,
        "same_server_distractors": args.same_server_distractors,
        "max_cases_per_distractor_count": args.max_cases_per_distractor_count,
        "balancing": "none; files are generated independently per split and pool size",
        "bm25_keywords": {
            "enabled": args.generate_bm25_keywords,
            "model": args.bm25_keyword_model,
            "max_tokens": args.bm25_keyword_max_tokens,
            "batch_size": args.bm25_keyword_batch_size,
            "max_batch_bytes": args.bm25_keyword_max_batch_bytes,
            "poll_seconds": args.bm25_keyword_poll_seconds,
            "limit": args.bm25_keyword_limit,
            "even_splits": args.even_splits,
            "splits": keyword_splits,
            "pool_counts": keyword_pool_counts,
        },
    }
    write_case_artifacts(
        cases,
        args.output_dir,
        config,
        args.yes,
        generate_bm25_keywords=args.generate_bm25_keywords,
        keyword_output_path=args.bm25_keyword_output,
        keyword_model=args.bm25_keyword_model,
        keyword_max_tokens=args.bm25_keyword_max_tokens,
        keyword_batch_size=args.bm25_keyword_batch_size,
        keyword_poll_seconds=args.bm25_keyword_poll_seconds,
        keyword_max_batch_bytes=args.bm25_keyword_max_batch_bytes,
        keyword_limit=args.bm25_keyword_limit,
        keyword_even_splits=args.even_splits,
        confirm_even_splits=not args.yes,
        keyword_splits=keyword_splits,
        keyword_pool_counts=keyword_pool_counts,
    )
    print(json.dumps(load_json(args.output_dir / "cases_manifest.json")["counts"], indent=2))


def run_generate_bm25_keywords(args: argparse.Namespace) -> None:
    """Run BM25 keyword generation from existing case files."""
    keyword_path = args.bm25_keyword_output or (args.output_dir / "bm25_queries.jsonl")
    keyword_splits = valid_splits(args.bm25_keyword_splits)
    keyword_pool_counts = positive_ints(args.bm25_keyword_pool_counts) if args.bm25_keyword_pool_counts else None
    per_pool_load_limit = args.bm25_keyword_limit if args.even_splits else None
    cases = load_selected_cases_from_output_dir(
        args.output_dir,
        keyword_splits,
        keyword_pool_counts,
        per_pool_limit=per_pool_load_limit,
    )
    keyword_config = {
        "enabled": True,
        "model": args.bm25_keyword_model,
        "max_tokens": args.bm25_keyword_max_tokens,
        "batch_size": args.bm25_keyword_batch_size,
        "max_batch_bytes": args.bm25_keyword_max_batch_bytes,
        "poll_seconds": args.bm25_keyword_poll_seconds,
        "limit": args.bm25_keyword_limit,
        "even_splits": args.even_splits,
        "splits": keyword_splits,
        "pool_counts": keyword_pool_counts,
    }
    generate_bm25_keywords_for_cases(
        cases=cases,
        output_path=keyword_path,
        model=args.bm25_keyword_model,
        max_tokens=args.bm25_keyword_max_tokens,
        batch_size=args.bm25_keyword_batch_size,
        poll_seconds=args.bm25_keyword_poll_seconds,
        max_batch_bytes=args.bm25_keyword_max_batch_bytes,
        limit=args.bm25_keyword_limit,
        even_splits=args.even_splits,
        confirm_even_splits=True,
        splits=keyword_splits,
        pool_counts=keyword_pool_counts,
    )
    update_cases_manifest_with_bm25(args.output_dir, keyword_path, keyword_config)
    vprint("BM25 keyword generation completed from existing cases.")


def run_build_all(args: argparse.Namespace) -> None:
    """Run library build and case generation from one source load."""
    rows = load_mcp_flow_rows(
        args.dataset_name,
        args.split,
        args.input_file,
        args.max_source_rows,
    )
    server_descriptions = load_server_descriptions(args.server_info_file)
    library_artifacts = build_tool_library(rows, server_descriptions)
    library_config = {
        "dataset_name": args.dataset_name,
        "split": args.split,
        "input_file": str(args.input_file) if args.input_file else None,
        "max_source_rows": args.max_source_rows,
        "source_rows_loaded": len(rows),
        "server_info_file": str(args.server_info_file),
        "split_method": "md5(original_server_name) % 100; train <70, val <85, else test",
    }
    write_library_artifacts(library_artifacts, args.output_dir, library_config)

    args.tool_library_file = args.output_dir / "canonical_tool_library.json"
    args.mappings_file = args.output_dir / "mappings/tool_name_mappings.json"
    run_generate_cases(
        args,
        rows=rows,
        tool_library=library_artifacts["tool_library"],
        mappings=library_artifacts["mappings"],
    )


def resolve_output_dir(args: argparse.Namespace) -> None:
    """Resolve dynamic output directory defaults after parsing command args."""
    if not hasattr(args, "output_dir") or args.output_dir is not None:
        return
    if (
        args.command == "build-all"
        and getattr(args, "generate_bm25_keywords", False)
        and getattr(args, "max_source_rows", None) is not None
    ):
        args.output_dir = FINAL_EXPERIMENT_ROOT / "data" / f"bm25_{args.max_source_rows}"
    else:
        args.output_dir = FINAL_EXPERIMENT_ROOT / "data/generated"


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    load_project_env()
    resolve_output_dir(args)

    if args.command == "build-library":
        run_build_library(args)
    elif args.command == "generate-cases":
        run_generate_cases(args)
    elif args.command == "generate-bm25-keywords":
        run_generate_bm25_keywords(args)
    elif args.command == "build-all":
        run_build_all(args)
    else:
        raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
