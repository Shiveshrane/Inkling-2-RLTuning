"""Dataset factory for Track A (N-hop pointer chasing) and Track B (Countdown).

Generates deterministic, non-overlapping frozen JSONL splits on CPU and provides
a CLI entrypoint: `python -m src.tasks --output_dir data/`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import string
from typing import Any, Iterable, Sequence

NODE_POOL: list[str] = [f"{c}{d}" for c in string.ascii_uppercase for d in "123456789"]

SPLIT_SEEDS: dict[str, int] = {
    "train": 1000,
    "val": 2000,
    "test": 3000,
    "sft": 4000,
}

# Exact split sizes from PLAN.md §2.1
TRACK_A_TRAIN_SPEC: list[tuple[int, int]] = [(d, 500) for d in (2, 4, 6, 8, 10, 12)]
TRACK_A_VAL_SPEC: list[tuple[int, int]] = [(d, 50) for d in (2, 4, 6, 8, 10, 12)]
TRACK_A_TEST_SPEC: list[tuple[int, int]] = [(d, 200) for d in (2, 4, 6, 8, 12, 16)]
TRACK_A_SFT_SPEC: list[tuple[int, int]] = [
    (2, 67),
    (4, 67),
    (6, 67),
    (8, 67),
    (10, 66),
    (12, 66),
]

TRACK_B_DEFAULTS: dict[str, Any] = {
    "min_value": 1,
    "max_value": 50,
    "min_target": 20,
    "max_target": 500,
}


def format_nhop_prompt(edges: Sequence[tuple[str, str]], start_node: str, depth: int) -> str:
    """Format an N-hop pointer chasing prompt matching PLAN.md §2.2."""
    edge_str = ", ".join(f"{src}->{dst}" for src, dst in edges)
    return (
        "Follow the directed state map below.\n"
        f"Edges: {edge_str}\n"
        f"Starting at {start_node}, what is the node after exactly {depth} hops?\n"
        "Put your final answer inside \\boxed{}."
    )


def format_nhop_sft_completion(intermediate_states: Sequence[str]) -> str:
    """Build deterministic step-by-step SFT trace from intermediate_states."""
    if len(intermediate_states) < 2:
        raise ValueError("intermediate_states must contain at least 2 nodes.")
    lines = [f"Start at {intermediate_states[0]}."]
    for hop in range(1, len(intermediate_states)):
        lines.append(
            f"Hop {hop}: {intermediate_states[hop - 1]} -> {intermediate_states[hop]}"
        )
    lines.append(f"Final answer: \\boxed{{{intermediate_states[-1]}}}")
    return "\n".join(lines)


def _is_sequential_forward_subsequence(
    edges: Sequence[tuple[str, str]],
    primary_edges: Sequence[tuple[str, str]],
) -> bool:
    """Return True if all primary path edges appear consecutively in forward order."""
    n = len(primary_edges)
    if n < 2 or len(edges) < n:
        return False
    target = list(primary_edges)
    for start in range(len(edges) - n + 1):
        if list(edges[start : start + n]) == target:
            return True
    return False


def generate_nhop_sample(
    depth: int,
    rng: random.Random,
    sample_id: str,
    num_distractor_edges: int = 6,
) -> dict[str, Any]:
    """Generate a single acyclic N-hop pointer-chasing sample with no sink-node leak.

    Graph topology (for default num_distractor_edges=6):
      - Primary path:      s_0 -> s_1 -> ... -> s_d              (d edges)
      - Extension chain:   s_d -> e_1 -> e_2 -> e_3              (3 edges; eliminates sink leak on s_d)
      - Disconnected chain: c_0 -> c_1 -> c_2 -> c_3             (3 edges; creates >= 2 sink nodes)
    Every node has out-degree <= 1 and the graph is strictly acyclic.
    """
    if depth < 1:
        raise ValueError(f"depth must be >= 1, got {depth}.")
    if num_distractor_edges < 2:
        raise ValueError(
            f"num_distractor_edges must be >= 2 to prevent sink-node leak, got {num_distractor_edges}."
        )

    ext_len = max(1, num_distractor_edges // 2)
    disc_len = num_distractor_edges - ext_len
    total_nodes = (depth + 1) + ext_len + (disc_len + 1)
    if total_nodes > len(NODE_POOL):
        raise ValueError(
            f"Requested {total_nodes} unique nodes, exceeding NODE_POOL size {len(NODE_POOL)}."
        )

    chosen = rng.sample(NODE_POOL, total_nodes)
    idx = 0
    primary_nodes = chosen[idx : idx + depth + 1]
    idx += depth + 1
    ext_nodes = chosen[idx : idx + ext_len]
    idx += ext_len
    disc_nodes = chosen[idx : idx + disc_len + 1]

    primary_edges = [
        (primary_nodes[i], primary_nodes[i + 1]) for i in range(depth)
    ]
    ext_edges: list[tuple[str, str]] = []
    if ext_nodes:
        ext_edges.append((primary_nodes[-1], ext_nodes[0]))
        for i in range(len(ext_nodes) - 1):
            ext_edges.append((ext_nodes[i], ext_nodes[i + 1]))

    disc_edges = [
        (disc_nodes[i], disc_nodes[i + 1]) for i in range(len(disc_nodes) - 1)
    ]

    all_edges = primary_edges + ext_edges + disc_edges
    rng.shuffle(all_edges)
    while _is_sequential_forward_subsequence(all_edges, primary_edges):
        rng.shuffle(all_edges)

    return {
        "id": sample_id,
        "task": "nhop",
        "depth": depth,
        "prompt": format_nhop_prompt(all_edges, primary_nodes[0], depth),
        "ground_truth": primary_nodes[-1],
        "intermediate_states": primary_nodes,
        "rg_entry": None,
    }


def generate_track_a_split(
    depth_counts: Sequence[tuple[int, int]],
    seed: int,
    num_distractor_edges: int = 6,
    seen_prompts: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Generate a deterministic Track A split with zero prompt overlap."""
    rng = random.Random(seed)
    local_seen = set(seen_prompts) if seen_prompts is not None else set()
    rows: list[dict[str, Any]] = []

    for depth, count in depth_counts:
        for idx in range(count):
            sample_id = f"nhop_d{depth:02d}_{idx:05d}"
            while True:
                row = generate_nhop_sample(
                    depth=depth,
                    rng=rng,
                    sample_id=sample_id,
                    num_distractor_edges=num_distractor_edges,
                )
                if row["prompt"] not in local_seen:
                    local_seen.add(row["prompt"])
                    rows.append(row)
                    break

    if seen_prompts is not None:
        seen_prompts.update(local_seen)
    return rows


def generate_track_a_sft(
    depth_counts: Sequence[tuple[int, int]],
    seed: int,
    num_distractor_edges: int = 6,
    seen_prompts: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Generate deterministic Track A synthetic SFT traces from intermediate_states."""
    base_rows = generate_track_a_split(
        depth_counts=depth_counts,
        seed=seed,
        num_distractor_edges=num_distractor_edges,
        seen_prompts=seen_prompts,
    )
    sft_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(base_rows):
        sft_rows.append(
            {
                "id": f"nhop_sft_{idx:05d}",
                "task": "nhop",
                "depth": row["depth"],
                "prompt": row["prompt"],
                "completion": format_nhop_sft_completion(row["intermediate_states"]),
                "ground_truth": row["ground_truth"],
                "intermediate_states": row["intermediate_states"],
                "rg_entry": None,
            }
        )
    return sft_rows


def format_countdown_prompt(numbers: Sequence[int], target: int) -> str:
    """Format a Countdown prompt matching PLAN.md §2.3."""
    numbers_list = list(numbers)
    return (
        f"Using all the numbers {numbers_list}, create an arithmetic expression that equals {target}.\n"
        "You can only use each number once. Use only +, -, *, / and parentheses (no '=' sign).\n"
        "Put your final expression inside \\boxed{}."
    )


def generate_track_b_split(
    size: int,
    seed: int,
    min_numbers: int,
    max_numbers: int,
    seen_keys: set[tuple[tuple[int, ...], int]] | None = None,
    seen_prompts: set[str] | None = None,
    min_value: int = TRACK_B_DEFAULTS["min_value"],
    max_value: int = TRACK_B_DEFAULTS["max_value"],
    min_target: int = TRACK_B_DEFAULTS["min_target"],
    max_target: int = TRACK_B_DEFAULTS["max_target"],
) -> list[dict[str, Any]]:
    """Adapt reasoning-gym Countdown dataset into the canonical project schema."""
    import reasoning_gym

    buffer_size = size + max(50, size // 5)
    dataset = reasoning_gym.create_dataset(
        "countdown",
        size=buffer_size,
        seed=seed,
        min_numbers=min_numbers,
        max_numbers=max_numbers,
        min_value=min_value,
        max_value=max_value,
        min_target=min_target,
        max_target=max_target,
    )

    local_keys = set(seen_keys) if seen_keys is not None else set()
    local_prompts = set(seen_prompts) if seen_prompts is not None else set()
    rows: list[dict[str, Any]] = []

    attempt_idx = 0
    while len(rows) < size:
        if attempt_idx >= len(dataset):
            # Deterministically expand buffer if unusually many duplicates occur
            buffer_size *= 2
            dataset = reasoning_gym.create_dataset(
                "countdown",
                size=buffer_size,
                seed=seed,
                min_numbers=min_numbers,
                max_numbers=max_numbers,
                min_value=min_value,
                max_value=max_value,
                min_target=min_target,
                max_target=max_target,
            )
        item = dataset[attempt_idx]
        attempt_idx += 1

        meta = item["metadata"]
        numbers = [int(x) for x in meta["numbers"]]
        target = int(meta["target"])
        key = (tuple(sorted(numbers)), target)
        if key in local_keys:
            continue

        prompt = format_countdown_prompt(numbers, target)
        if prompt in local_prompts:
            continue

        local_keys.add(key)
        local_prompts.add(prompt)

        rg_entry: dict[str, Any] = {
            "numbers": numbers,
            "target": target,
            "source_dataset": meta.get("source_dataset", "countdown"),
            "source_index": meta.get("source_index", attempt_idx - 1),
        }
        idx = len(rows)
        rows.append(
            {
                "id": f"countdown_n{len(numbers)}_{idx:05d}",
                "task": "countdown",
                "depth": len(numbers),
                "prompt": prompt,
                "ground_truth": str(item["answer"]),
                "intermediate_states": [],
                "rg_entry": rg_entry,
            }
        )

    if seen_keys is not None:
        seen_keys.update(local_keys)
    if seen_prompts is not None:
        seen_prompts.update(local_prompts)
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    """Write rows to a JSONL file and return the number of rows written."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load all records from a JSONL file."""
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def generate_all_datasets(output_dir: str | Path) -> dict[str, int]:
    """Generate all 7 frozen JSONL files specified in PLAN.md §2.1."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    counts: dict[str, int] = {}

    # Track A (shared seen_prompts enforces zero cross-split leakage)
    seen_a_prompts: set[str] = set()
    track_a_files = [
        (
            "track_a_train.jsonl",
            generate_track_a_split(
                TRACK_A_TRAIN_SPEC,
                seed=SPLIT_SEEDS["train"],
                seen_prompts=seen_a_prompts,
            ),
        ),
        (
            "track_a_val.jsonl",
            generate_track_a_split(
                TRACK_A_VAL_SPEC,
                seed=SPLIT_SEEDS["val"],
                seen_prompts=seen_a_prompts,
            ),
        ),
        (
            "track_a_test.jsonl",
            generate_track_a_split(
                TRACK_A_TEST_SPEC,
                seed=SPLIT_SEEDS["test"],
                seen_prompts=seen_a_prompts,
            ),
        ),
        (
            "track_a_sft.jsonl",
            generate_track_a_sft(
                TRACK_A_SFT_SPEC,
                seed=SPLIT_SEEDS["sft"],
                seen_prompts=seen_a_prompts,
            ),
        ),
    ]
    for filename, rows in track_a_files:
        counts[filename] = write_jsonl(out / filename, rows)

    # Track B (shared seen_keys and seen_prompts enforce zero cross-split leakage)
    seen_b_keys: set[tuple[tuple[int, ...], int]] = set()
    seen_b_prompts: set[str] = set()
    track_b_files = [
        (
            "track_b_train.jsonl",
            generate_track_b_split(
                size=2000,
                seed=SPLIT_SEEDS["train"],
                min_numbers=4,
                max_numbers=5,
                seen_keys=seen_b_keys,
                seen_prompts=seen_b_prompts,
            ),
        ),
        (
            "track_b_val.jsonl",
            generate_track_b_split(
                size=200,
                seed=SPLIT_SEEDS["val"],
                min_numbers=4,
                max_numbers=5,
                seen_keys=seen_b_keys,
                seen_prompts=seen_b_prompts,
            ),
        ),
        (
            "track_b_test.jsonl",
            generate_track_b_split(
                size=500,
                seed=SPLIT_SEEDS["test"],
                min_numbers=4,
                max_numbers=6,
                seen_keys=seen_b_keys,
                seen_prompts=seen_b_prompts,
            ),
        ),
    ]
    for filename, rows in track_b_files:
        counts[filename] = write_jsonl(out / filename, rows)

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate frozen Track A and Track B datasets for inkling-latent-rl."
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/",
        help="Directory where the 7 frozen .jsonl files will be written.",
    )
    args = parser.parse_args()

    counts = generate_all_datasets(args.output_dir)
    print(f"Generated {len(counts)} dataset files in {args.output_dir}:")
    for filename, count in counts.items():
        print(f"  {filename}: {count} rows")


if __name__ == "__main__":
    main()
