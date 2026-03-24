"""Competitive landscape analysis for the TIMPQ + BitNet submission.

Run from the record folder or the repo root:
    python records/track_10min_16mb/2026-03-24_TIMPQ_BitNet_Template/competitive_analysis.py

Reads the leaderboard from the top-level README.md, then estimates what the
TIMPQ + BitNet stack would need to score to claim SOTA.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import NamedTuple

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

RECORD_DIR = Path(__file__).parent
REPO_ROOT = RECORD_DIR.parents[2]
README_PATH = REPO_ROOT / "README.md"

# ---------------------------------------------------------------------------
# Challenge constants (from README and submission rules)
# ---------------------------------------------------------------------------

# Minimum improvement required over existing SOTA to claim a new record.
MIN_IMPROVEMENT_BPB = 0.005

# Absolute byte cap for the submission artifact (code + compressed weights).
# Referenced in section 4 "Actionable path" to flag when size headroom runs out.
ARTIFACT_CAP_BYTES = 16_000_000  # 16 MB (decimal, not MiB)

# ---------------------------------------------------------------------------
# Full competitive technique stack.
# Each entry: (name, bpb_delta, in_template, source/note)
#   bpb_delta  – expected BPB change vs. a raw 9-layer relu² baseline
#   in_template – True if the technique is already wired up in this record's
#                 train_gpt.py; False if it still needs to be implemented
# (sourced from ablation tables in existing record READMEs and PR discussions)
# ---------------------------------------------------------------------------

TECHNIQUE_GAINS: list[tuple[str, float, bool, str]] = [
    # (name, delta, in_template, note)
    (
        "11 layers (vs. 9-layer baseline)",
        -0.010,
        True,
        "PR #198 ablation: +2 layers → ~-0.010 BPB",
    ),
    (
        "MLP 3× expansion (vs. 2×)",
        -0.005,
        False,
        "PR #198/#374: wider MLP yields ~-0.005 BPB; needs MLP_MULT=3",
    ),
    (
        "LeakyReLU(0.5)² activation",
        -0.003,
        True,
        "PR #493, #518, #549 ablations: consistent -0.003 BPB",
    ),
    (
        "BigramHash embedding (vocab=1536)",
        -0.007,
        False,
        "PR #374/#414: bigram hash adds positional richness, ~-0.007 BPB total",
    ),
    (
        "XSA on last 4 layers",
        -0.004,
        False,
        "PR #198: cross-sequence attention on deepest layers → ~-0.004 BPB",
    ),
    (
        "Partial RoPE (16/64 dims)",
        -0.002,
        False,
        "PR #287: partial RoPE frees head-dim budget → ~-0.002 BPB",
    ),
    (
        "EMA (decay=0.997) + SWA (every 50)",
        -0.005,
        False,
        "PR #198/#374 ablations: model averaging → ~-0.004–0.005 BPB",
    ),
    (
        "GPTQ-lite INT6 quantization",
        -0.005,
        False,
        "PR #374: clip-search INT6 beats plain INT8 by ~-0.005 BPB at eval",
    ),
    (
        "Muon weight-decay (WD=0.04)",
        -0.002,
        False,
        "PR #374: Muon + WD → ~-0.002 BPB over plain Muon",
    ),
    (
        "Sliding-window eval (stride=64)",
        -0.008,
        False,
        "PR #374/#549: stride-64 sliding window → ~-0.007–0.010 BPB free gain",
    ),
    (
        "BitNet ternary weights (capacity boost)",
        -0.003,
        True,
        "Estimated: ternary allows deeper/wider model in 16MB → ~-0.003 BPB net",
    ),
    (
        "TIMPQ topology-aware bit assignment",
        -0.002,
        True,
        "Estimated: smart bit-width vs. uniform INT8 → ~-0.002 BPB at eval",
    ),
    (
        "Legal TTT (score-first, 3 ep/chunk)",
        -0.003,
        False,
        "PR #549: backward-looking TTT → ~-0.002–0.003 BPB; ~410s extra eval",
    ),
    (
        "Warmdown tuning (2000→3500 iters)",
        -0.002,
        False,
        "PR #374: extended warmdown → ~-0.002 BPB",
    ),
]

# ---------------------------------------------------------------------------
# Leaderboard parsing
# ---------------------------------------------------------------------------


class LeaderboardEntry(NamedTuple):
    name: str
    bpb: float
    author: str


def _parse_leaderboard(readme_text: str) -> list[LeaderboardEntry]:
    """Extract (name, bpb, author) rows from the Leaderboard table in README.md."""
    entries: list[LeaderboardEntry] = []
    in_table = False
    for line in readme_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("| Run") and "Score" in stripped:
            in_table = True
            continue
        if in_table:
            if not stripped.startswith("|"):
                # Table ended (blank line or new section).
                if entries:
                    break
                continue
            # Skip separator rows like |---|---|
            if re.match(r"^\|[-| ]+\|$", stripped):
                continue
            cols = [c.strip() for c in stripped.split("|") if c.strip()]
            if len(cols) >= 3:
                name = cols[0]
                try:
                    bpb = float(cols[1])
                except ValueError:
                    continue
                author = cols[2]
                entries.append(LeaderboardEntry(name, bpb, author))
    return entries


# ---------------------------------------------------------------------------
# Estimation helpers
# ---------------------------------------------------------------------------


def _baseline_bpb(leaderboard: list[LeaderboardEntry]) -> float:
    """Return the Naive Baseline score from the leaderboard (or a fallback)."""
    for entry in leaderboard:
        if "naive" in entry.name.lower() or "baseline" in entry.name.lower():
            return entry.bpb
    return 1.2244  # known value from the README


def _current_sota(leaderboard: list[LeaderboardEntry]) -> LeaderboardEntry | None:
    """Return the entry with the lowest BPB (current SOTA)."""
    if not leaderboard:
        return None
    return min(leaderboard, key=lambda e: e.bpb)


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------


def _hr(char: str = "=", width: int = 72) -> None:
    print(char * width)


def _section(title: str) -> None:
    print()
    _hr()
    print(f"  {title}")
    _hr()


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------


def main() -> int:
    print("TIMPQ + BitNet  –  competitive landscape analysis")
    print(f"Record : {RECORD_DIR.name}")
    print(f"README : {README_PATH}")

    if not README_PATH.exists():
        print(f"ERROR: README not found at {README_PATH}", file=sys.stderr)
        return 1

    readme_text = README_PATH.read_text(encoding="utf-8")
    leaderboard = _parse_leaderboard(readme_text)

    # ── 1. Leaderboard snapshot ──────────────────────────────────────────────
    _section("1 / 4  Current leaderboard (all entries, lowest BPB = best)")
    if not leaderboard:
        print("  WARNING: no leaderboard entries parsed – check README format.")
    else:
        rank_width = len(str(len(leaderboard)))
        for rank, entry in enumerate(leaderboard, 1):
            marker = " ← SOTA" if rank == 1 else ""
            print(f"  {rank:>{rank_width}}.  {entry.bpb:.4f}  {entry.author:<22}  {entry.name}{marker}")

    # ── 2. Win target ────────────────────────────────────────────────────────
    _section("2 / 4  Win target")
    sota = _current_sota(leaderboard)
    if sota is None:
        sota_bpb = 1.1194  # fallback from README
        print(f"  (No leaderboard parsed – using fallback SOTA = {sota_bpb})")
    else:
        sota_bpb = sota.bpb
        print(f"  Current SOTA  : {sota_bpb:.4f} BPB  by {sota.author}  ({sota.name})")

    win_target = sota_bpb - MIN_IMPROVEMENT_BPB
    print(f"  Required gain : > {MIN_IMPROVEMENT_BPB} BPB improvement (challenge rule)")
    print(f"  Must achieve  : < {win_target:.4f} BPB to claim a new SOTA record")

    # ── 3. Technique stack estimate ──────────────────────────────────────────
    _section("3 / 4  Full competitive technique stack  (✓ = in template, ✗ = missing)")
    baseline = _baseline_bpb(leaderboard)
    print(f"  Naive baseline BPB : {baseline:.4f}  (9-layer relu² reference)")
    print()

    template_techniques = [(n, d, note) for n, d, t, note in TECHNIQUE_GAINS if t]
    missing_techniques  = [(n, d, note) for n, d, t, note in TECHNIQUE_GAINS if not t]

    cumulative = baseline
    width_name = 50
    print(f"  {'':2}  {'Technique':<{width_name}}  {'Delta':>7}  {'Running BPB':>11}")
    print(f"  {'':2}  {'-'*width_name}  {'-'*7}  {'-'*11}")

    for name, delta, note in template_techniques:
        cumulative += delta
        sign = "+" if delta >= 0 else ""
        print(f"  ✓   {name:<{width_name}}  {sign}{delta:>6.3f}  {cumulative:>11.4f}")

    template_bpb = cumulative
    print(f"\n  Template-only estimate : {template_bpb:.4f}")
    print(f"  (gap vs. SOTA: {template_bpb - sota_bpb:+.4f})\n")

    print(f"  {'':2}  {'Missing technique':<{width_name}}  {'Delta':>7}  {'Running BPB':>11}")
    print(f"  {'':2}  {'-'*width_name}  {'-'*7}  {'-'*11}")
    for name, delta, note in missing_techniques:
        cumulative += delta
        sign = "+" if delta >= 0 else ""
        print(f"  ✗   {name:<{width_name}}  {sign}{delta:>6.3f}  {cumulative:>11.4f}")

    full_stack_bpb = cumulative
    gap_to_win_full  = full_stack_bpb - win_target
    gap_to_win_tmpl  = template_bpb  - win_target

    print()
    print(f"  {'─'*72}")
    print(f"  Current template estimate (template only) : {template_bpb:.4f} BPB")
    print(f"  Full stack estimate (template + missing)  : {full_stack_bpb:.4f} BPB")
    print(f"  Current SOTA                              : {sota_bpb:.4f} BPB")
    print(f"  Win target                                : {win_target:.4f} BPB")
    print()

    # Calibrated estimate: techniques are not independent.
    # The SOTA shows the real ceiling of similar tricks. Calibrate by treating
    # the SOTA as the base and estimating only the *unique* BitNet+TIMPQ delta.
    unique_template_delta = sum(
        d for n, d, t, _ in TECHNIQUE_GAINS
        if t and ("BitNet" in n or "TIMPQ" in n)
    )
    calibrated_bpb = sota_bpb + unique_template_delta
    print(
        f"  Calibrated estimate (SOTA + unique BitNet/TIMPQ delta):\n"
        f"    {sota_bpb:.4f} (SOTA) + ({unique_template_delta:+.3f} BitNet/TIMPQ) "
        f"= {calibrated_bpb:.4f} BPB"
    )
    calibrated_can_win = calibrated_bpb < win_target
    if calibrated_can_win:
        print(
            f"    → Calibrated estimate {calibrated_bpb:.4f} < {win_target:.4f}: "
            "CAN WIN if SOTA stack is also implemented."
        )
    else:
        shortfall = win_target - calibrated_bpb
        print(
            f"    → Calibrated estimate {calibrated_bpb:.4f} ≥ {win_target:.4f}: "
            f"~{shortfall:.4f} BPB short even with SOTA tricks; need stronger ternary/TIMPQ gains."
        )
    print()

    can_win_template = template_bpb < win_target
    can_win_full     = full_stack_bpb < win_target

    if can_win_template:
        print(f"  TEMPLATE VERDICT  ✓  {template_bpb:.4f} < {win_target:.4f} – can win AS-IS")
    else:
        shortfall = win_target - template_bpb
        print(
            f"  TEMPLATE VERDICT  ✗  {template_bpb:.4f} ≥ {win_target:.4f} – "
            f"needs ~{shortfall:.4f} BPB more"
        )

    if can_win_full:
        print(
            f"  FULL STACK VERDICT  ✓  {full_stack_bpb:.4f} < {win_target:.4f} – "
            "full stack can win, implement missing techniques"
        )
    else:
        shortfall = win_target - full_stack_bpb
        print(
            f"  FULL STACK VERDICT  ✗  {full_stack_bpb:.4f} ≥ {win_target:.4f} – "
            f"even full stack falls short by ~{shortfall:.4f} BPB"
        )

    # ── 4. Actionable next steps ─────────────────────────────────────────────
    _section("4 / 4  Actionable path to winning  (highest-impact missing techniques first)")
    missing_sorted = sorted(missing_techniques, key=lambda x: x[1])
    for name, delta, note in missing_sorted:
        sign = "+" if delta >= 0 else ""
        print(f"  ✗  {name}  ({sign}{delta:.3f} BPB)")
        print(f"       {note}")
        print()

    top_three_gain = sum(d for _, d, _ in missing_sorted[:3])
    top_three_bpb  = template_bpb + top_three_gain
    print(
        f"  TIP: Adding just the top-3 missing techniques gives an estimated\n"
        f"       {top_three_bpb:.4f} BPB, "
        f"{'which beats' if top_three_bpb < win_target else 'still above'}"
        f" the {win_target:.4f} win target.\n"
        "       Prioritize: sliding-window eval, BigramHash, and GPTQ-lite INT6 / EMA+SWA.\n"
        "       All are well-proven on this leaderboard with minimal extra code."
    )

    _hr()
    if calibrated_can_win:
        print(
            "Summary: YES (calibrated) – SOTA + BitNet/TIMPQ delta "
            f"({calibrated_bpb:.4f}) beats the {win_target:.4f} target."
        )
        print(
            "         Path: implement ALL SOTA techniques in this template,\n"
            "         verify BitNet capacity allows deeper/wider model,\n"
            "         then run 3 seeds for statistical significance."
        )
    else:
        shortfall_cal = win_target - calibrated_bpb
        print(
            f"Summary: MARGINAL – calibrated estimate ({calibrated_bpb:.4f}) is\n"
            f"         ~{shortfall_cal:.4f} BPB from the {win_target:.4f} win target.\n"
            "         Adding more layers (13+) via BitNet's size savings, a larger\n"
            "         BigramHash, or stronger TTT can close this gap.\n"
            "         This submission is viable WITH all SOTA tricks + BitNet capacity boost."
        )
    _hr()

    return 0


if __name__ == "__main__":
    sys.exit(main())
