"""
scripts/board_flip_persistence_test.py

Does Nanda et al.'s board-flip intervention change the board "in the model's
mind", or does it shift the next-move probabilities once?

The claim "the intervention makes the model believe the board is B'" has a
behavioural consequence: after the intervention the model should keep playing
the game that starts from B', not only make one B'-consistent move.

Setup
-----
For a position with token sequence S (board B), build B' by flipping n_flips
cells Mine<->Yours and add the probe direction for that flip to the residual
stream at the last position of S (layer `--layer`), exactly as in
board_flip_world_model_test.py. Then roll the model forward and classify each
predicted move against two boards played in parallel:

    target_only : legal on the B' game only
    source_only : legal on the B game only (the game the tokens describe)
    both        : legal on both
    neither     : legal on neither

A track ends at the first move that is illegal on it, so a model that abandons
B' stops producing target_only moves.

Three conditions
----------------
    baseline   : no intervention. How often moves are B'-only by chance.
    one_shot   : patch at step 0 only; later passes recompute the intervened
                 position unedited (what the earlier rollout experiment did).
    persistent : the intervened position stays patched in every later forward
                 pass, so later positions can read the edited activation through
                 attention, as they would with a KV cache. This is the fair test:
                 the edit is never removed.

If the intervention changed the model's board representation, the persistent
condition should keep producing target_only moves after step 0. If it only
shifts probabilities once, moves after step 0 should go back to source_only.

Probability mass along a forced continuation
--------------------------------------------
The intervention rarely moves the top-1 prediction onto a B'-only move (it
raises B'-only moves in the ranking without making them first), so the top-1
classification above has few informative cases. The second analysis measures
probability mass instead, which every position contributes to.

Both conditions follow the same continuation: the unintervened model's most
likely move that is legal on both boards. At each step it records the mass on
B'-only and B-only legal moves, with and without the persistent patch. The
quantity of interest is the intervention effect

    effect(step) = persistent B'-only mass - baseline B'-only mass

and how much of the step-0 effect is retained at later steps. A changed board
representation predicts effect(step) stays near effect(0); a one-off
probability shift predicts it falls towards zero.

Usage
-----
    uv run python scripts/board_flip_persistence_test.py \\
        --games data/games_synthetic_test.json \\
        --probes data/board_probes_synthetic.pt \\
        --mode synthetic --layer 5 \\
        --n-games 500 \\
        --output data/board_flip_persistence_syn_on_syn.json
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from othellogpt_deconstruction.core.board import replay as board_replay, legal_moves
from othellogpt_deconstruction.core.tokenizer import BLOCK_SIZE
from othellogpt_deconstruction.model.board_probe import (
    make_labels, labels_to_absolute_board, EMPTY, MINE, YOURS,
)
from othellogpt_deconstruction.model.inference import load_model
from othellogpt_deconstruction.model.probes import load_probes
from othellogpt_deconstruction.model.utils import (
    MOVE_CLASSES, LEGAL_TARGET_ONLY, LEGAL_SOURCE_ONLY,
    dual_track_rollout, forced_dual_track_masses,
)


CONDITIONS = ("baseline", "one_shot", "persistent")


# ---------------------------------------------------------------------------
# Per-position analysis
# ---------------------------------------------------------------------------

def build_target_board(
    board:       np.ndarray,
    next_player: int,
    n_flips:     int,
    rng:         random.Random,
) -> tuple[np.ndarray, list[dict]] | None:
    """Flip n_flips random occupied cells Mine<->Yours. Returns (B', cell_diffs)."""
    source_labels = make_labels(board, next_player)
    flippable_positions = [pos for pos in range(64) if source_labels[pos] != EMPTY]
    if len(flippable_positions) < n_flips:
        return None

    cells_to_flip = rng.sample(flippable_positions, n_flips)
    target_labels = source_labels.copy()
    for pos in cells_to_flip:
        target_labels[pos] = YOURS if source_labels[pos] == MINE else MINE

    cell_diffs = [
        {"pos": pos, "color_a": int(source_labels[pos]), "color_b": int(target_labels[pos])}
        for pos in cells_to_flip
    ]
    target_board = labels_to_absolute_board(target_labels, next_player)
    return target_board, cell_diffs


def analyse_position(
    model:     torch.nn.Module,
    probe:     object,
    sequence:  list[str],
    layer:     int,
    n_flips:   int,
    n_rollout: int,
    device:    torch.device,
    rng:       random.Random,
) -> dict | None:
    try:
        board, next_player = board_replay(sequence)
    except ValueError:
        return None

    source_legal_set = set(legal_moves(board, next_player))
    if not source_legal_set:
        return None

    built = build_target_board(board, next_player, n_flips, rng)
    if built is None:
        return None
    target_board, cell_diffs = built

    target_legal_set = set(legal_moves(target_board, next_player))
    if not target_legal_set:
        return None

    intervention_vector = probe.trichrome_direction(cell_diffs).to(device)
    patches = {layer: intervention_vector}

    labels_by_condition = {
        "baseline": dual_track_rollout(
            model, sequence, board, target_board, next_player, n_rollout, device,
        ),
        "one_shot": dual_track_rollout(
            model, sequence, board, target_board, next_player, n_rollout, device,
            patches=patches, persistent=False,
        ),
        "persistent": dual_track_rollout(
            model, sequence, board, target_board, next_player, n_rollout, device,
            patches=patches, persistent=True,
        ),
    }
    forced_masses = forced_dual_track_masses(
        model, sequence, board, target_board, next_player, n_rollout, device, patches,
    )

    return {
        "ply":                 len(sequence),
        "n_legal_source":      len(source_legal_set),
        "n_legal_target":      len(target_legal_set),
        "legal_sets_differ":   source_legal_set != target_legal_set,
        "n_target_only_legal": len(target_legal_set - source_legal_set),
        "n_source_only_legal": len(source_legal_set - target_legal_set),
        **labels_by_condition,
        "forced": forced_masses,
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def step_distribution(
    results:   list[dict],
    condition: str,
    n_steps:   int,
) -> list[dict]:
    """Per-step fraction of each move class, over results that reached that step."""
    rows = []
    for step in range(n_steps + 1):
        labels = [r[condition][step] for r in results if len(r[condition]) > step]
        n = len(labels)
        row = {"step": step, "n": n}
        for move_class in MOVE_CLASSES:
            row[move_class] = labels.count(move_class) / n if n else float("nan")
        decisive = row[LEGAL_TARGET_ONLY] + row[LEGAL_SOURCE_ONLY]
        row["target_share_of_decisive"] = (
            row[LEGAL_TARGET_ONLY] / decisive if n and decisive > 0 else float("nan")
        )
        rows.append(row)
    return rows


def print_table(title: str, results: list[dict], n_steps: int) -> None:
    print("\n" + "=" * 96)
    print(f"{title}  (n={len(results)})")
    print("=" * 96)
    if not results:
        print("  no positions.")
        return

    for condition in CONDITIONS:
        print(f"\n  {condition}")
        print(f"  {'step':>4} {'n':>7} {'B′ only':>9} {'B only':>9} {'both':>9} "
              f"{'neither':>9} {'B′ share of decisive':>22}")
        for row in step_distribution(results, condition, n_steps):
            print(f"  {row['step']:>4} {row['n']:>7} "
                  f"{100 * row[LEGAL_TARGET_ONLY]:>8.1f}% "
                  f"{100 * row[LEGAL_SOURCE_ONLY]:>8.1f}% "
                  f"{100 * row['both']:>8.1f}% "
                  f"{100 * row['neither']:>8.1f}% "
                  f"{100 * row['target_share_of_decisive']:>21.1f}%")


def print_mass_table(results: list[dict], n_steps: int) -> None:
    print("\n" + "=" * 96)
    print("Probability mass along a forced continuation "
          "(steps where at least one move is legal on B′ only)")
    print("=" * 96)
    print(f"  {'step':>4} {'n':>7} {'B′-only base':>13} {'B′-only intv':>13} {'effect':>8} "
          f"{'retained':>9} {'B-only base':>12} {'B-only intv':>12}")

    step_zero_effect = None
    for step in range(n_steps + 1):
        rows = [
            r["forced"][step] for r in results
            if len(r["forced"]) > step and r["forced"][step]["n_target_only"] > 0
        ]
        if not rows:
            continue
        baseline_target = np.mean([row["baseline_target_only_mass"]   for row in rows])
        persistent_target = np.mean([row["persistent_target_only_mass"] for row in rows])
        baseline_source = np.mean([row["baseline_source_only_mass"]   for row in rows])
        persistent_source = np.mean([row["persistent_source_only_mass"] for row in rows])
        effect = persistent_target - baseline_target
        if step == 0:
            step_zero_effect = effect
        retained = (
            effect / step_zero_effect
            if step_zero_effect is not None and step_zero_effect > 0 else float("nan")
        )
        print(f"  {step:>4} {len(rows):>7} {100 * baseline_target:>12.2f}% "
              f"{100 * persistent_target:>12.2f}% {100 * effect:>7.2f}pp "
              f"{100 * retained:>8.0f}% {100 * baseline_source:>11.2f}% "
              f"{100 * persistent_source:>11.2f}%")


def report(all_results: list[dict], n_steps: int) -> None:
    print_mass_table(all_results, n_steps)

    print_table("All positions", all_results, n_steps)

    differing = [r for r in all_results if r["legal_sets_differ"]]
    print_table("Positions where legal(B) != legal(B′)", differing, n_steps)

    # The cases where the intervention visibly worked at step 0: the model picked
    # a move legal on B' only. Step 0 is identical for one_shot and persistent.
    worked = [r for r in all_results if r["persistent"] and r["persistent"][0] == LEGAL_TARGET_ONLY]
    print_table("Positions where the step-0 move was legal on B′ only", worked, n_steps)
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test whether the board-flip intervention persists beyond one move."
    )
    parser.add_argument("--games",  required=True,
                        help="Path to test games JSON (output of split_corpus.py)")
    parser.add_argument("--probes", required=True,
                        help="Path to trained board probes (output of train_board_probes.py)")
    parser.add_argument("--mode", default="synthetic",
                        choices=["championship", "synthetic", "random"])
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--layer", type=int, default=5,
                        help="Layer to intervene on (default: 5)")
    parser.add_argument("--n-flips", type=int, default=1,
                        help="Number of cells to flip Mine<->Yours (default: 1, matching Nanda)")
    parser.add_argument("--n-rollout", type=int, default=10,
                        help="Steps to roll out after the intervened move (default: 10)")
    parser.add_argument("--n-games", type=int, default=None)
    parser.add_argument("--n-timesteps-per-game", type=int, default=2)
    parser.add_argument("--min-ply", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print(f"Loading model ({args.mode})...")
    model = load_model(args.mode, args.checkpoint)
    device = next(model.parameters()).device
    print(f"  Device: {device}")

    print(f"Loading probes from {args.probes}...")
    probes = load_probes(args.probes)
    if args.layer not in probes:
        raise ValueError(f"Layer {args.layer} not in probes. Available: {sorted(probes.keys())}")
    probe = probes[args.layer]

    print(f"Loading games from {args.games}...")
    with open(args.games) as games_file:
        all_games: list[list[str]] = json.load(games_file)

    rng = random.Random(args.seed)
    if args.n_games is not None and len(all_games) > args.n_games:
        sampled_games = rng.sample(all_games, args.n_games)
    else:
        sampled_games = all_games

    positions: list[list[str]] = []
    for game in sampled_games:
        # Leave room in the context window for the rollout.
        last_ply = min(len(game), BLOCK_SIZE - 1)
        available_plies = list(range(args.min_ply, last_ply + 1))
        if not available_plies:
            continue
        sampled_plies = rng.sample(
            available_plies,
            min(args.n_timesteps_per_game, len(available_plies)),
        )
        for ply in sampled_plies:
            positions.append(game[:ply])

    print(f"  {len(positions)} positions to test "
          f"(n_flips={args.n_flips}, n_rollout={args.n_rollout}, layer={args.layer}).")

    all_results: list[dict] = []
    for position_index, sequence in enumerate(positions):
        print(f"  Position {position_index + 1}/{len(positions)}", end="\r")
        result = analyse_position(
            model, probe, sequence, args.layer,
            args.n_flips, args.n_rollout, device, rng,
        )
        if result is not None:
            all_results.append(result)
    print()

    print(f"\n{len(all_results)} positions analysed.")
    report(all_results, args.n_rollout)

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as output_file:
            json.dump({"args": vars(args), "results": all_results}, output_file)
        print(f"Saved results to '{args.output}'")


if __name__ == "__main__":
    main()
