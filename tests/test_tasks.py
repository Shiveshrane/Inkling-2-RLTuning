"""Unit tests for Track A (N-hop) and Track B (Countdown) dataset generation."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import random
import re

import pytest

from src.rewards import extract_boxed, verify_countdown, verify_nhop
from src.tasks import (
    SPLIT_SEEDS,
    format_nhop_sft_completion,
    generate_all_datasets,
    generate_nhop_sample,
    generate_track_a_sft,
    generate_track_a_split,
    generate_track_b_split,
    load_jsonl,
)

NODE_RE = re.compile(r"^[A-Z][1-9]$")
EDGE_LINE_RE = re.compile(r"^Edges: (.+)$", re.MULTILINE)
START_RE = re.compile(r"Starting at ([A-Z][1-9]), what is the node after exactly (\d+) hops\?")

EXPECTED_DATA_COUNTS = {
    "track_a_train.jsonl": 3000,
    "track_a_val.jsonl": 300,
    "track_a_test.jsonl": 1200,
    "track_a_sft.jsonl": 400,
    "track_b_train.jsonl": 2000,
    "track_b_val.jsonl": 200,
    "track_b_test.jsonl": 500,
}

REQUIRED_ROW_KEYS = {
    "id",
    "task",
    "depth",
    "prompt",
    "ground_truth",
    "intermediate_states",
    "rg_entry",
}


def _parse_edges_from_prompt(prompt: str) -> list[tuple[str, str]]:
    match = EDGE_LINE_RE.search(prompt)
    assert match is not None, f"Missing Edges line in prompt:\n{prompt}"
    raw_pairs = [part.strip() for part in match.group(1).split(",")]
    edges: list[tuple[str, str]] = []
    for pair in raw_pairs:
        src, dst = pair.split("->")
        edges.append((src.strip(), dst.strip()))
    return edges


def _has_cycle(adj: dict[str, str]) -> bool:
    for start in adj:
        seen: set[str] = set()
        curr: str | None = start
        while curr is not None:
            if curr in seen:
                return True
            seen.add(curr)
            curr = adj.get(curr)
    return False


def _assert_valid_nhop_row(row: dict) -> None:
    assert REQUIRED_ROW_KEYS.issubset(row.keys())
    assert row["task"] == "nhop"
    assert row["rg_entry"] is None

    depth = row["depth"]
    states = row["intermediate_states"]
    assert len(states) == depth + 1
    assert len(set(states)) == len(states)
    assert all(NODE_RE.match(n) for n in states)
    assert row["ground_truth"] == states[-1]

    start_match = START_RE.search(row["prompt"])
    assert start_match is not None
    assert start_match.group(1) == states[0]
    assert int(start_match.group(2)) == depth
    assert "\\boxed{}" in row["prompt"]

    edges = _parse_edges_from_prompt(row["prompt"])
    assert len(edges) == depth + 6

    # Unique outgoing edges (out-degree <= 1 for every node)
    sources = [src for src, _ in edges]
    assert len(sources) == len(set(sources)), "Duplicate outgoing edge detected"

    adj = dict(edges)
    assert not _has_cycle(adj), "Cycle detected in graph"

    # Follow edges from s_0 and verify exact intermediate states match
    traversed = [states[0]]
    curr = states[0]
    for _ in range(depth):
        assert curr in adj, f"Dead end before depth {depth}: {curr}"
        curr = adj[curr]
        traversed.append(curr)
    assert traversed == states

    # Anti-shortcut: ground_truth MUST have an outgoing edge (no sink-node leak)
    assert row["ground_truth"] in adj, "Sink-node leak: ground_truth has no outgoing edge"
    all_nodes = {u for e in edges for u in e}
    sink_nodes = all_nodes - set(adj.keys())
    assert len(sink_nodes) >= 2, f"Expected >= 2 sink nodes, got {sink_nodes}"
    assert row["ground_truth"] not in sink_nodes

    # Shuffled edge order: primary path edges must not appear consecutively in forward order
    primary_edges = [(states[i], states[i + 1]) for i in range(depth)]
    if depth >= 2:
        for i in range(len(edges) - depth + 1):
            assert edges[i : i + depth] != primary_edges, "Primary edges are unshuffled"


def test_nhop_determinism() -> None:
    r1 = generate_nhop_sample(depth=6, rng=random.Random(123), sample_id="test_0")
    r2 = generate_nhop_sample(depth=6, rng=random.Random(123), sample_id="test_0")
    assert r1 == r2
    _assert_valid_nhop_row(r1)


def test_nhop_all_depths_valid() -> None:
    rows = generate_track_a_split(
        [(d, 10) for d in (2, 4, 6, 8, 10, 12, 16)],
        seed=999,
    )
    assert len(rows) == 70
    for row in rows:
        _assert_valid_nhop_row(row)


def test_nhop_sft_trace_format() -> None:
    rows = generate_track_a_sft([(2, 3), (4, 3)], seed=4000)
    assert len(rows) == 6
    for row in rows:
        _assert_valid_nhop_row(row)
        completion = row["completion"]
        expected = format_nhop_sft_completion(row["intermediate_states"])
        assert completion == expected
        pred = extract_boxed(completion)
        assert pred is not None
        assert verify_nhop(pred, row["ground_truth"])


def test_nhop_no_cross_split_overlap() -> None:
    seen: set[str] = set()
    train = generate_track_a_split([(2, 20), (4, 20)], seed=SPLIT_SEEDS["train"], seen_prompts=seen)
    val = generate_track_a_split([(2, 10), (4, 10)], seed=SPLIT_SEEDS["val"], seen_prompts=seen)
    test = generate_track_a_split([(2, 10), (16, 10)], seed=SPLIT_SEEDS["test"], seen_prompts=seen)
    sft = generate_track_a_sft([(2, 10), (4, 10)], seed=SPLIT_SEEDS["sft"], seen_prompts=seen)

    sets = [
        {r["prompt"] for r in train},
        {r["prompt"] for r in val},
        {r["prompt"] for r in test},
        {r["prompt"] for r in sft},
    ]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            assert sets[i].isdisjoint(sets[j])


def test_track_b_schema_and_verifier_agreement() -> None:
    seen_keys: set = set()
    seen_prompts: set = set()
    train = generate_track_b_split(
        size=20, seed=SPLIT_SEEDS["train"], min_numbers=4, max_numbers=5,
        seen_keys=seen_keys, seen_prompts=seen_prompts,
    )
    test = generate_track_b_split(
        size=20, seed=SPLIT_SEEDS["test"], min_numbers=4, max_numbers=6,
        seen_keys=seen_keys, seen_prompts=seen_prompts,
    )
    assert {r["prompt"] for r in train}.isdisjoint({r["prompt"] for r in test})
    assert all(r["depth"] in (4, 5) for r in train)
    assert all(r["depth"] in (4, 5, 6) for r in test)

    for row in train + test:
        assert REQUIRED_ROW_KEYS.issubset(row.keys())
        assert row["task"] == "countdown"
        assert row["intermediate_states"] == []
        assert isinstance(row["rg_entry"], dict)
        assert "numbers" in row["rg_entry"] and "target" in row["rg_entry"]
        assert len(row["rg_entry"]["numbers"]) == row["depth"]
        assert "\\boxed{}" in row["prompt"]
        assert verify_countdown(row["ground_truth"], row["rg_entry"]), (
            f"Reference answer failed verify_countdown: {row}"
        )


def test_generate_all_datasets_tmp(tmp_path: Path) -> None:
    # Fast smoke check of individual JSONL writer/loader and schema round-trip
    rows = generate_track_a_split([(2, 2), (4, 2)], seed=1234)
    from src.tasks import write_jsonl

    out_file = tmp_path / "sample.jsonl"
    assert write_jsonl(out_file, rows) == 4
    loaded = load_jsonl(out_file)
    assert loaded == rows


def test_frozen_data_directory_matches_plan_spec() -> None:
    data_dir = Path("data")
    if not data_dir.exists() or not all((data_dir / name).exists() for name in EXPECTED_DATA_COUNTS):
        pytest.skip("data/ not yet generated; run python -m src.tasks --output_dir data/")

    # Row counts
    loaded_splits: dict[str, list[dict]] = {}
    for filename, expected_count in EXPECTED_DATA_COUNTS.items():
        rows = load_jsonl(data_dir / filename)
        assert len(rows) == expected_count, (
            f"{filename}: expected {expected_count} rows, got {len(rows)}"
        )
        loaded_splits[filename] = rows

    # Track A depth distributions
    assert Counter(r["depth"] for r in loaded_splits["track_a_train.jsonl"]) == {
        d: 500 for d in (2, 4, 6, 8, 10, 12)
    }
    assert Counter(r["depth"] for r in loaded_splits["track_a_val.jsonl"]) == {
        d: 50 for d in (2, 4, 6, 8, 10, 12)
    }
    assert Counter(r["depth"] for r in loaded_splits["track_a_test.jsonl"]) == {
        d: 200 for d in (2, 4, 6, 8, 12, 16)
    }
    assert all(r["depth"] != 16 for r in loaded_splits["track_a_train.jsonl"])
    assert all(r["depth"] != 16 for r in loaded_splits["track_a_val.jsonl"])

    # Zero prompt overlap across Track A splits
    a_sets = [
        {r["prompt"] for r in loaded_splits[name]}
        for name in ("track_a_train.jsonl", "track_a_val.jsonl", "track_a_test.jsonl", "track_a_sft.jsonl")
    ]
    for i in range(len(a_sets)):
        for j in range(i + 1, len(a_sets)):
            assert a_sets[i].isdisjoint(a_sets[j])

    # Zero prompt/key overlap across Track B splits
    b_prompt_sets = [
        {r["prompt"] for r in loaded_splits[name]}
        for name in ("track_b_train.jsonl", "track_b_val.jsonl", "track_b_test.jsonl")
    ]
    b_key_sets = [
        {(tuple(sorted(r["rg_entry"]["numbers"])), r["rg_entry"]["target"]) for r in loaded_splits[name]}
        for name in ("track_b_train.jsonl", "track_b_val.jsonl", "track_b_test.jsonl")
    ]
    for i in range(3):
        for j in range(i + 1, 3):
            assert b_prompt_sets[i].isdisjoint(b_prompt_sets[j])
            assert b_key_sets[i].isdisjoint(b_key_sets[j])

    # OOD 6-number Countdown only in test split
    assert all(r["depth"] in (4, 5) for r in loaded_splits["track_b_train.jsonl"])
    assert all(r["depth"] in (4, 5) for r in loaded_splits["track_b_val.jsonl"])
    assert any(r["depth"] == 6 for r in loaded_splits["track_b_test.jsonl"])

    # Validate every Track A row and every Track B reference answer
    for name in ("track_a_train.jsonl", "track_a_val.jsonl", "track_a_test.jsonl"):
        for row in loaded_splits[name]:
            _assert_valid_nhop_row(row)
    for row in loaded_splits["track_a_sft.jsonl"]:
        _assert_valid_nhop_row(row)
        assert verify_nhop(extract_boxed(row["completion"]) or "", row["ground_truth"])

    for name in ("track_b_train.jsonl", "track_b_val.jsonl", "track_b_test.jsonl"):
        for row in loaded_splits[name]:
            assert verify_countdown(row["ground_truth"], row["rg_entry"]), (
                f"Failed in {name}: {row['id']} -> {row['ground_truth']}"
            )
