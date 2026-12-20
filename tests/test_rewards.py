"""Verifier audit tests for src/rewards.py (50 positive, 50 negative, anti-collapse)."""

from __future__ import annotations

import pytest

from src.rewards import (
    compute_reward,
    count_tokens,
    extract_boxed,
    verify_countdown,
    verify_countdown_with_rg,
)


class _WhitespaceTokenizer:
    """Deterministic mock tokenizer mimicking tokenizer.encode(..., add_special_tokens=False)."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        assert add_special_tokens is False
        return list(range(len(text.split())))


# ---------------------------------------------------------------------------
# extract_boxed tests
# ---------------------------------------------------------------------------

def test_extract_boxed_cases() -> None:
    assert extract_boxed("Answer is \\boxed{R4}.") == "R4"
    assert extract_boxed("First \\boxed{A1} then final \\boxed{B8}.") == "B8"
    assert extract_boxed("Nested \\boxed{\\text{R4}}") == "\\text{R4}"
    assert extract_boxed("Nested frac \\boxed{\\frac{1}{2}}") == "\\frac{1}{2}"
    assert extract_boxed("Whitespace \\boxed{  25 * 4 + 3  }") == "25 * 4 + 3"
    assert extract_boxed("No box here") is None
    assert extract_boxed("") is None
    assert extract_boxed("Unclosed \\boxed{R4") is None
    assert extract_boxed("Empty \\boxed{   }") is None
    assert extract_boxed("Valid \\boxed{R4} then unclosed \\boxed{Z9") == "R4"
    assert (
        extract_boxed("Answer is \\boxed{R9}. User says put final answer inside \\boxed{}.")
        == "R9"
    )


def test_extract_boxed_nhop_d08_00000_regression() -> None:
    """Replicate nhop_d08_00000 greedy transcript where trailing empty \\boxed{} followed \\boxed{R9}."""
    transcript = (
        "\nHop 1: I2 -> V7\nHop 2: V7 -> D1\nHop 3: D1 -> Z8\nHop 4: Z8 -> A9\n"
        "Hop 5: A9 -> B5\nHop 6: B5 -> I3\nHop 7: I3 -> U5\nHop 8: U5 -> R9\n"
        "The node after exactly 8 hops is \\boxed{R9}.We need answer math problem. "
        "Start I2. Hop8 U5->R9: node R9. Answer R9. Need final inside boxed. "
        "User says put final answer inside \\boxed{}. We can include concise explanation."
    )
    assert extract_boxed(transcript) == "R9"
    reward, info = compute_reward(
        text=transcript,
        ground_truth="R9",
        token_count=381,
        budget_tokens=384,
        lam=0.0,
        task="nhop",
    )
    assert reward == pytest.approx(1.0)
    assert info["pred"] == "R9"
    assert info["correct"] is True
    assert info["has_box"] is True


# ---------------------------------------------------------------------------
# 50 positive formatted cases (25 Track A + 25 Track B) => reward == 1.0
# ---------------------------------------------------------------------------

TRACK_A_POSITIVES = [
    (f"Hop trace... \\boxed{{{node}}}", node)
    for node in [
        "A1", "B2", "C3", "D4", "E5", "F6", "G7", "H8", "I9", "J1",
        "K2", "L3", "M4", "N5", "O6", "P7", "Q8", "R9", "S1", "T2",
    ]
] + [
    ("Using LaTeX text wrapper \\boxed{\\text{U3}}", "U3"),
    ("Multiple boxes: wrong \\boxed{X1}, final \\boxed{V4}", "V4"),
    ("Math delimiters \\boxed{$W5$}", "W5"),
    ("Bold node \\boxed{\\mathbf{Y6}}", "Y6"),
    ("Roman node \\boxed{\\mathrm{Z7}}", "Z7"),
]

# All 25 Track B positives differ structurally/algebraically from ground_truth strings
TRACK_B_POSITIVES = [
    ("25 * 4 + 12 - 7", "4 * 25 - 7 + 12", [4, 7, 12, 25], 105),
    ("4 * 25 + 12 - 7", "(25 * 4) + (12 - 7)", [4, 7, 12, 25], 105),
    ("2 + 3 + 4 + 5", "5 + 4 + 3 + 2", [2, 3, 4, 5], 14),
    ("10 * 5 - 3 + 1", "1 - 3 + 5 * 10", [1, 3, 5, 10], 48),
    ("(6 + 4) * 3 - 2", "3 * (4 + 6) - 2", [2, 3, 4, 6], 28),
    ("20 / 4 + 7 + 3", "7 + 3 + (20 / 4)", [3, 4, 7, 20], 15),
    ("8 * 5 + 4 - 2", "4 + 8 * 5 - 2", [2, 4, 5, 8], 42),
    ("9 * 6 - 4 - 2", "(6 * 9) - (2 + 4)", [2, 4, 6, 9], 48),
    ("12 * 3 + 6 - 4", "6 - 4 + (3 * 12)", [3, 4, 6, 12], 38),
    ("15 / 3 * 4 + 2", "(4 * 15) / 3 + 2", [2, 3, 4, 15], 22),
    ("7 * 8 + 2 - 6", "(8 * 7) + 2 - 6", [2, 6, 7, 8], 52),
    ("16 / 2 + 5 * 3", "(5 * 3) + (16 / 2)", [2, 3, 5, 16], 23),
    ("11 + 9 + 6 - 1", "(11 + 6) + (9 - 1)", [1, 6, 9, 11], 25),
    ("14 * 2 + 8 - 4", "8 + 14 * 2 - 4", [2, 4, 8, 14], 32),
    ("18 / 3 + 10 + 5", "10 + (18 / 3) + 5", [3, 5, 10, 18], 21),
    ("24 / 6 + 9 * 2", "2 * 9 + 24 / 6", [2, 6, 9, 24], 22),
    ("5 * 5 + 4 + 1", "1 + 4 + (5 * 5)", [1, 4, 5, 5], 30),
    ("30 / 5 + 7 + 8", "8 + 7 + 30 / 5", [5, 7, 8, 30], 21),
    ("13 * 2 + 6 - 3", "6 + (2 * 13) - 3", [2, 3, 6, 13], 29),
    ("21 * 7 / 3 - 19 - 3", "((7 * 21) / 3) - 19 - 3", [3, 3, 7, 19, 21], 27),
    ("100 / 4 + 10 - 5", "10 - 5 + 100 / 4", [4, 5, 10, 100], 30),
    ("40 / 8 + 12 + 3", "3 + 12 + (40 \\div 8)", [3, 8, 12, 40], 20),
    ("6 * 7 + 5 - 1", "5 + (6 \\times 7) - 1", [1, 5, 6, 7], 46),
    ("8 - 2 + 48 + 18 - 16 + 15", "-16 + 48 + 18 + 15 + 8 - 2", [2, 8, 15, 16, 18, 48], 71),
    ("(3 + 5) * (7 - 2)", "(7 - 2) * (5 + 3)", [2, 3, 5, 7], 40),
]


def test_50_positive_cases_score_1_0() -> None:
    assert len(TRACK_A_POSITIVES) == 25
    assert len(TRACK_B_POSITIVES) == 25

    for completion, gt in TRACK_A_POSITIVES:
        reward, info = compute_reward(
            text=completion,
            ground_truth=gt,
            token_count=20,
            budget_tokens=180,
            lam=0.002,
            task="nhop",
        )
        assert reward == pytest.approx(1.0)
        assert info["correct"] is True
        assert info["has_box"] is True
        assert info["penalty"] == pytest.approx(0.0)

    for gt, pred_expr, numbers, target in TRACK_B_POSITIVES:
        completion = f"Reasoning...\n\\boxed{{{pred_expr}}}"
        rg_entry = {"numbers": numbers, "target": target}
        reward, info = compute_reward(
            text=completion,
            ground_truth=gt,
            token_count=20,
            budget_tokens=180,
            lam=0.002,
            task="countdown",
            rg_entry=rg_entry,
        )
        assert reward == pytest.approx(1.0), f"Failed for {pred_expr} (gt={gt})"
        assert info["correct"] is True
        assert info["has_box"] is True
        assert info["penalty"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 50 negative cases => reward == 0.0 (no valid box) or 0.1 (valid box, wrong)
# ---------------------------------------------------------------------------

NO_BOX_NEGATIVES = [
    "",
    "   ",
    "The answer is R4.",
    "Unclosed \\boxed{R4",
    "Empty \\boxed{}",
    "Whitespace box \\boxed{   }",
    "Just thinking step by step without formatting",
    "Hop 1: A1 -> B2 -> C3",
    "25 * 4 + 12 - 7 = 105",
    "box{R4}",
]

WRONG_TRACK_A_NEGATIVES = [
    ("\\boxed{A2}", "A1"),
    ("\\boxed{a1}", "A1"),
    ("\\boxed{A10}", "A1"),
    ("\\boxed{A 1}", "A1"),
    ("\\boxed{B8}", "K3"),
    ("\\boxed{R4 -> T1}", "T1"),
    ("\\boxed{Z9}", "Z8"),
    ("\\boxed{NONE}", "M7"),
    ("\\boxed{123}", "P9"),
    ("First \\boxed{A1} then \\boxed{B2}", "A1"),
    ("\\boxed{C3.}", "C3"),
    ("\\boxed{D4,}", "D4"),
    ("\\boxed{\\text{WRONG}}", "Q5"),
    ("\\boxed{K4}", "K3"),
    ("\\boxed{A1} \\boxed{B2}", "A1"),
]

WRONG_COUNTDOWN_NEGATIVES = [
    # Number reuse
    ("25 + 25 + 25 + 25 + 5", [4, 7, 12, 25], 105),
    ("4 * 25 + 4 + 1", [4, 7, 12, 25], 105),
    ("5 * 5 * 5", [5, 25], 125),
    ("2 + 2 + 2 + 2", [2, 4, 6, 8], 8),
    # Missing number
    ("25 * 4 + 5", [4, 5, 7, 25], 105),
    ("4 * 25", [4, 7, 12, 25], 100),
    ("10 + 10", [10, 10, 5], 20),
    # Extra number
    ("25 * 4 + 12 - 7 + 1", [4, 7, 12, 25], 106),
    ("4 + 7 + 12 + 25 + 0", [4, 7, 12, 25], 48),
    # Target literal shortcut
    ("105", [4, 7, 12, 25], 105),
    ("105 + 0", [4, 7, 12, 25], 105),
    # Contains '=' sign
    ("25 * 4 + 12 - 7 = 105", [4, 7, 12, 25], 105),
    ("105 = 25 * 4 + 12 - 7", [4, 7, 12, 25], 105),
    # Division by zero
    ("25 / (4 - 4) + 12 + 7", [4, 4, 7, 12, 25], 105),
    ("10 / (5 - 5)", [5, 5, 10], 20),
    # Injection / disallowed AST
    ("__import__('os').system('echo hi')", [4, 7, 12, 25], 105),
    ("eval('105')", [4, 7, 12, 25], 105),
    ("2 ** 3 + 4 + 5", [2, 3, 4, 5], 17),
    ("25.0 * 4 + 12 - 7", [4, 7, 12, 25], 105),
    ("True + 4 + 7 + 12 + 25", [4, 7, 12, 25], 49),
    # Wrong arithmetic result (exact numbers used)
    ("25 * 4 + 12 + 7", [4, 7, 12, 25], 105),
    ("25 + 4 + 12 + 7", [4, 7, 12, 25], 105),
    ("25 * 7 - 12 - 4", [4, 7, 12, 25], 105),
    ("4 * 12 + 25 - 7", [4, 7, 12, 25], 105),
    # Empty / syntax error
    ("25 * + 4", [4, 7, 12, 25], 105),
]


def test_50_negative_cases_score_0_0_or_0_1() -> None:
    total = len(NO_BOX_NEGATIVES) + len(WRONG_TRACK_A_NEGATIVES) + len(WRONG_COUNTDOWN_NEGATIVES)
    assert total == 50

    for text in NO_BOX_NEGATIVES:
        reward, info = compute_reward(
            text=text,
            ground_truth="R4",
            token_count=10,
            budget_tokens=180,
            lam=0.002,
            task="nhop",
        )
        assert reward == pytest.approx(0.0), f"Expected 0.0 for {text!r}, got {reward}"
        assert info["has_box"] is False
        assert info["correct"] is False

    for text, gt in WRONG_TRACK_A_NEGATIVES:
        reward, info = compute_reward(
            text=text,
            ground_truth=gt,
            token_count=10,
            budget_tokens=180,
            lam=0.002,
            task="nhop",
        )
        assert reward == pytest.approx(0.1), f"Expected 0.1 for {text!r} vs {gt}, got {reward}"
        assert info["has_box"] is True
        assert info["correct"] is False

    for expr, numbers, target in WRONG_COUNTDOWN_NEGATIVES:
        reward, info = compute_reward(
            text=f"\\boxed{{{expr}}}",
            ground_truth="",
            token_count=10,
            budget_tokens=180,
            lam=0.002,
            task="countdown",
            rg_entry={"numbers": numbers, "target": target},
        )
        assert reward == pytest.approx(0.1), f"Expected 0.1 for {expr!r}, got {reward}"
        assert info["has_box"] is True
        assert info["correct"] is False


def test_verify_countdown_agrees_with_reasoning_gym_on_valid_expr() -> None:
    rg_entry = {"numbers": [4, 7, 12, 25], "target": 105}
    expr = "(25 * 4) + (12 - 7)"
    assert verify_countdown(expr, rg_entry) is True
    assert verify_countdown_with_rg(expr, rg_entry) == pytest.approx(1.0)


def test_anti_collapse_invariant_and_monotonicity() -> None:
    # Even at 10,000 tokens and aggressive slope, correct strictly beats wrong at 1 token
    r_correct_huge, info_c = compute_reward(
        text="\\boxed{B8}",
        ground_truth="B8",
        token_count=10_000,
        budget_tokens=25,
        lam=0.010,
        task="nhop",
    )
    r_wrong_tiny, _ = compute_reward(
        text="\\boxed{Z9}",
        ground_truth="B8",
        token_count=1,
        budget_tokens=25,
        lam=0.010,
        task="nhop",
    )
    r_nobox_zero, _ = compute_reward(
        text="",
        ground_truth="B8",
        token_count=0,
        budget_tokens=25,
        lam=0.010,
        task="nhop",
    )
    assert r_correct_huge == pytest.approx(0.5)
    assert info_c["penalty"] == pytest.approx(0.5)
    assert r_correct_huge > r_wrong_tiny > r_nobox_zero

    # Monotonic non-increasing reward with token_count for correct answers
    scores = [
        compute_reward("\\boxed{B8}", "B8", tok, budget_tokens=80, lam=0.005)[0]
        for tok in (10, 80, 100, 140, 180, 250, 1000)
    ]
    assert scores[0] == pytest.approx(1.0)
    assert scores[1] == pytest.approx(1.0)
    assert scores[2] == pytest.approx(0.9)
    assert scores[3] == pytest.approx(0.7)
    assert scores[4] == pytest.approx(0.5)
    assert scores[5] == pytest.approx(0.5)
    assert scores[6] == pytest.approx(0.5)
    for earlier, later in zip(scores, scores[1:]):
        assert earlier >= later


def test_count_tokens_requires_tokenizer_or_ids() -> None:
    tok = _WhitespaceTokenizer()
    assert count_tokens("a b c d", tokenizer=tok) == 4
    assert count_tokens("ignored text", token_ids=[1, 2, 3]) == 3
    with pytest.raises(ValueError):
        count_tokens("no tokenizer provided")


def test_dynamic_ramp_prevents_saturation_on_240_to_330_tokens() -> None:
    """Regression: within-range correct rollouts MUST yield rwd_std > 0 in every stage."""
    import numpy as np
    from src.config import compute_ramp_lam, default_budget_curriculum
    from src.rewards import BudgetScheduleReward

    stages = default_budget_curriculum(unconstrained=False, max_completion_length=320)
    assert [(s.budget_tokens, s.max_completion_length) for s in stages] == [
        (160, 320),
        (80, 256),
        (25, 192),
    ]

    for stage in stages:
        expected_lam = compute_ramp_lam(stage.budget_tokens, stage.max_completion_length)
        assert stage.lam == pytest.approx(expected_lam)

        # Four strictly increasing lengths inside (budget, max_completion_length)
        span = stage.max_completion_length - stage.budget_tokens
        token_lengths = [
            stage.budget_tokens + max(1, int(span * frac))
            for frac in (0.15, 0.35, 0.60, 0.85)
        ]
        completions = ["\\boxed{B8}"] * len(token_lengths)
        ground_truths = ["B8"] * len(token_lengths)

        reward_fn = BudgetScheduleReward(
            stages=stages,
            initial_step=stage.start_step,
            unconstrained=False,
            max_completion_length=stage.max_completion_length,
        )
        rewards = reward_fn(
            completions=completions,
            ground_truth=ground_truths,
            task="nhop",
            completion_ids=[[1] * n for n in token_lengths],
        )
        # Strictly decreasing inside (0.5, 1.0) with positive reward std
        assert all(0.5 < r < 1.0 for r in rewards), f"{stage.name}: {rewards}"
        assert rewards == sorted(rewards, reverse=True)
        assert len(set(round(r, 9) for r in rewards)) == 4
        assert float(np.std(rewards)) > 0.0, f"{stage.name}: rwd_std == 0"

        # Boundary checks: <= budget => 1.0; == max_completion_length => 0.5
        r_at_budget = compute_reward(
            "\\boxed{B8}", "B8", stage.budget_tokens, stage.budget_tokens, expected_lam
        )[0]
        r_at_max = compute_reward(
            "\\boxed{B8}", "B8", stage.max_completion_length, stage.budget_tokens, expected_lam
        )[0]
        r_wrong = compute_reward(
            "\\boxed{Z9}", "B8", 1, stage.budget_tokens, expected_lam
        )[0]
        r_invalid = compute_reward(
            "no box", "B8", 0, stage.budget_tokens, expected_lam
        )[0]
        assert r_at_budget == pytest.approx(1.0)
        assert r_at_max == pytest.approx(0.5)
        assert r_wrong == pytest.approx(0.1)
        assert r_invalid == pytest.approx(0.0)
        assert r_at_max > r_wrong > r_invalid

    # Unconstrained mode keeps lam=0.0 across all stages
    unconstrained_fn = BudgetScheduleReward(
        stages=stages,
        initial_step=75,
        unconstrained=True,
        max_completion_length=320,
    )
    assert unconstrained_fn.current_lam == pytest.approx(0.0)
    u_rewards = unconstrained_fn(
        completions=["\\boxed{B8}"] * 4,
        ground_truth=["B8"] * 4,
        task="nhop",
        completion_ids=[[1] * n for n in (180, 210, 250, 290)],
    )
    assert u_rewards == [pytest.approx(1.0)] * 4


def test_dynamic_ramp_when_stage_lam_is_none() -> None:
    """BudgetStage(lam=None) resolves dynamically to 0.5 / max(1, max_len - budget)."""
    from src.config import BudgetStage
    from src.rewards import BudgetScheduleReward

    stage = BudgetStage(
        name="Dynamic",
        start_step=0,
        end_step=59,
        budget_tokens=220,
        lam=None,
        max_completion_length=384,
    )
    reward_fn = BudgetScheduleReward(stages=[stage], unconstrained=False)
    assert reward_fn.current_lam == pytest.approx(0.5 / (384 - 220))
    # At 302 tokens (midpoint between 220 and 384), reward must be exactly 0.75
    r_mid = reward_fn(
        completions=["\\boxed{B8}"],
        ground_truth=["B8"],
        task="nhop",
        completion_ids=[[1] * 302],
    )[0]
    assert r_mid == pytest.approx(0.75)
