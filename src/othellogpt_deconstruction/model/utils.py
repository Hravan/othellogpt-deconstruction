"""
src/othellogpt_deconstruction/model/utils.py

Shared inference utilities used across experiment scripts.

These helpers sit below the level of inference.py (which wraps the full
get_distribution pipeline) and above raw mingpt calls. They operate on
tensors rather than algebraic strings and are designed to be composed
inside loops that intervene on the residual stream between steps.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
import torch

from othellogpt_deconstruction.core.board import apply_move, legal_moves
from othellogpt_deconstruction.core.tokenizer import (
    BLOCK_SIZE, PAD_ID, itos, pos_to_alg, stoi, alg_to_pos,
)
from othellogpt_deconstruction.intervention.hooks import patch_activations


def encode_sequence(sequence: list[str], device: torch.device) -> torch.Tensor:
    """
    Encode a list of algebraic move strings into a padded token tensor.

    Returns
    -------
    Shape (1, BLOCK_SIZE) long tensor, padded with PAD_ID.
    """
    tokens = [stoi[alg_to_pos(move)] for move in sequence]
    padded = tokens + [PAD_ID] * (BLOCK_SIZE - len(tokens))
    return torch.tensor([padded], dtype=torch.long, device=device)


def forward_pass(
    model: torch.nn.Module,
    x: torch.Tensor,
    seq_length: int,
) -> torch.Tensor:
    """
    Run a single forward pass and return the next-move probability distribution.

    Parameters
    ----------
    model      : OthelloGPT model
    x          : (1, BLOCK_SIZE) token tensor
    seq_length : number of real tokens in x (used to index the last position)

    Returns
    -------
    1-D softmax probability tensor of shape (VOCAB_SIZE,).
    PAD token is set to -inf before softmax.
    """
    with torch.no_grad():
        logits, _ = model(x)
    last_logits = logits[0, seq_length - 1, :].clone()
    last_logits[PAD_ID] = float("-inf")
    return torch.softmax(last_logits, dim=-1)


def top1_position(probs: torch.Tensor) -> int:
    """
    Return the board position of the highest-probability predicted token.

    Returns -1 if the top token is PAD.
    """
    token = int(probs.argmax())
    return int(itos[token]) if token != PAD_ID else -1


def topn_positions(probs: torch.Tensor, n: int) -> set[int]:
    """
    Return the board positions of the top-n predicted tokens, skipping PAD.
    """
    top_tokens = probs.topk(n + 1).indices  # +1 in case PAD slips in
    positions: set[int] = set()
    for token in top_tokens:
        token = int(token)
        if token != PAD_ID:
            positions.add(int(itos[token]))
        if len(positions) == n:
            break
    return positions


def topn_errors(probs: torch.Tensor, legal_set: set[int]) -> float:
    """
    Compute the top-N error rate used by Nanda et al.

    Takes the top-N predicted positions (N = |legal_set|) and counts
    false positives + false negatives against legal_set.

    Returns 0.0 if legal_set is empty.
    """
    n = len(legal_set)
    if n == 0:
        return 0.0
    predicted = topn_positions(probs, n)
    return float(len(predicted - legal_set) + len(legal_set - predicted))


def rollout(
    model: torch.nn.Module,
    sequence: list[str],
    starting_board: np.ndarray,
    next_player: int,
    n_steps: int,
    device: torch.device,
) -> list[bool]:
    """
    Roll out n_steps moves from starting_board with no intervention.

    At each step feed the current sequence to the model, take top-1, and check
    legality. Always appends the predicted move to the sequence (even if
    illegal) so the model sees its own outputs.

    Returns
    -------
    List of booleans of length ≤ n_steps, where True = legal move predicted.
    """
    board = starting_board.copy()
    player = next_player
    seq = list(sequence)
    results = []

    for _ in range(n_steps):
        if len(seq) >= BLOCK_SIZE:
            break
        x = encode_sequence(seq, device)
        probs = forward_pass(model, x, len(seq))
        pos = top1_position(probs)
        if pos < 0:
            break

        legal_set = set(legal_moves(board, player))
        is_legal = pos in legal_set
        results.append(is_legal)

        if is_legal:
            board = apply_move(board, pos, player)
            player = 3 - player
            if not legal_moves(board, player):
                player = 3 - player

        seq.append(pos_to_alg(pos))

    return results


# ---------------------------------------------------------------------------
# Dual-track rollout
# ---------------------------------------------------------------------------

# Classification of a predicted move against the two tracked boards.
LEGAL_TARGET_ONLY = "target_only"   # legal on the intervened board B' only
LEGAL_SOURCE_ONLY = "source_only"   # legal on the board the tokens describe (B) only
LEGAL_BOTH        = "both"
LEGAL_NEITHER     = "neither"

MOVE_CLASSES = (LEGAL_TARGET_ONLY, LEGAL_SOURCE_ONLY, LEGAL_BOTH, LEGAL_NEITHER)


@dataclass
class BoardTrack:
    """
    One hypothesis about the game state during a rollout.

    A track follows the model's moves for as long as they are legal on it.
    The first move that is illegal on the track ends it: from then on nothing
    is legal on it, so every later move counts as not legal on this track.
    """
    board:  np.ndarray
    player: int
    alive:  bool = True

    def legal_set(self) -> set[int]:
        if not self.alive:
            return set()
        return set(legal_moves(self.board, self.player))

    def advance(self, position: int) -> None:
        if position not in self.legal_set():
            self.alive = False
            return
        self.board = apply_move(self.board, position, self.player)
        self.player = 3 - self.player
        if not legal_moves(self.board, self.player):
            self.player = 3 - self.player   # pass


def classify_move(position: int, source_legal: set[int], target_legal: set[int]) -> str:
    """Classify a predicted move by which of the two boards it is legal on."""
    legal_on_source = position in source_legal
    legal_on_target = position in target_legal
    if legal_on_target and legal_on_source:
        return LEGAL_BOTH
    if legal_on_target:
        return LEGAL_TARGET_ONLY
    if legal_on_source:
        return LEGAL_SOURCE_ONLY
    return LEGAL_NEITHER


def dual_track_rollout(
    model:          torch.nn.Module,
    sequence:       list[str],
    source_board:   np.ndarray,
    target_board:   np.ndarray,
    next_player:    int,
    n_steps:        int,
    device:         torch.device,
    patches:        dict[int, torch.Tensor] | None = None,
    persistent:     bool = True,
) -> list[str]:
    """
    Roll the model forward and classify every predicted move against two boards:
    the source board B (what the token sequence describes) and the target board
    B' (what an intervention claims the model now believes).

    Step 0 is the prediction for `sequence` itself, i.e. the move made under the
    intervention. Each later step appends the model's previous top-1 move to the
    sequence and predicts again.

    Parameters
    ----------
    patches    : layer -> intervention vector, applied at the last position of
                 `sequence` (the intervened position). None = no intervention.
    persistent : if True, the intervened position stays patched in every later
                 forward pass, so later positions can read the edited activation
                 through attention (as they would with a KV cache). If False, the
                 patch is applied at step 0 only and later passes recompute that
                 position unedited.

    Returns
    -------
    One label from MOVE_CLASSES per step. Shorter than n_steps + 1 if the
    context window fills up, the model predicts PAD, or both games are over.
    """
    intervened_position = len(sequence) - 1
    source_track = BoardTrack(source_board.copy(), next_player)
    target_track = BoardTrack(target_board.copy(), next_player)
    rollout_sequence = list(sequence)
    labels: list[str] = []

    for step in range(n_steps + 1):
        if len(rollout_sequence) >= BLOCK_SIZE:
            break
        source_legal = source_track.legal_set()
        target_legal = target_track.legal_set()
        if not source_legal and not target_legal:
            break

        apply_patch = patches is not None and (step == 0 or persistent)
        patch_context = (
            patch_activations(model, len(rollout_sequence), patches, position=intervened_position)
            if apply_patch else nullcontext()
        )
        x = encode_sequence(rollout_sequence, device)
        with patch_context:
            probs = forward_pass(model, x, len(rollout_sequence))

        position = top1_position(probs)
        if position < 0:
            break

        labels.append(classify_move(position, source_legal, target_legal))
        source_track.advance(position)
        target_track.advance(position)
        rollout_sequence.append(pos_to_alg(position))

    return labels


def probability_mass(probs: torch.Tensor, positions: set[int]) -> float:
    """Total probability the distribution assigns to the given board positions."""
    return float(sum(probs[stoi[position]] for position in positions))


def forced_dual_track_masses(
    model:        torch.nn.Module,
    sequence:     list[str],
    source_board: np.ndarray,
    target_board: np.ndarray,
    next_player:  int,
    n_steps:      int,
    device:       torch.device,
    patches:      dict[int, torch.Tensor],
) -> list[dict]:
    """
    Track how much probability the model puts on B'-only and B-only legal moves
    at each step, with and without a persistent intervention, along one shared
    continuation.

    Both conditions see the same token sequence at every step, so the only
    difference between them is the intervention. The continuation is the
    unintervened model's most likely move that is legal on both boards (so both
    games stay alive); the rollout stops when no such move exists.

    Without teacher forcing the conditions would play different moves and drift
    onto different positions, mixing the effect of the intervention with the
    effect of the moves it caused. Note that a one-shot intervention needs no
    separate run here: after step 0 its forward passes are identical to the
    unintervened ones.

    Returns
    -------
    One dict per step with the probability mass on target-only, source-only and
    shared legal moves for the unintervened ("baseline") and the persistently
    intervened ("persistent") model.
    """
    intervened_position = len(sequence) - 1
    source_track = BoardTrack(source_board.copy(), next_player)
    target_track = BoardTrack(target_board.copy(), next_player)
    rollout_sequence = list(sequence)
    steps: list[dict] = []

    for step in range(n_steps + 1):
        if len(rollout_sequence) >= BLOCK_SIZE:
            break
        source_legal = source_track.legal_set()
        target_legal = target_track.legal_set()
        shared_legal = source_legal & target_legal
        target_only_legal = target_legal - source_legal
        source_only_legal = source_legal - target_legal

        x = encode_sequence(rollout_sequence, device)
        probs_baseline = forward_pass(model, x, len(rollout_sequence))
        with patch_activations(model, len(rollout_sequence), patches, position=intervened_position):
            probs_persistent = forward_pass(model, x, len(rollout_sequence))

        steps.append({
            "step":              step,
            "n_target_only":     len(target_only_legal),
            "n_source_only":     len(source_only_legal),
            "baseline_target_only_mass":   probability_mass(probs_baseline,   target_only_legal),
            "baseline_source_only_mass":   probability_mass(probs_baseline,   source_only_legal),
            "baseline_shared_mass":        probability_mass(probs_baseline,   shared_legal),
            "persistent_target_only_mass": probability_mass(probs_persistent, target_only_legal),
            "persistent_source_only_mass": probability_mass(probs_persistent, source_only_legal),
            "persistent_shared_mass":      probability_mass(probs_persistent, shared_legal),
        })

        if not shared_legal:
            break
        continuation = max(shared_legal, key=lambda position: float(probs_baseline[stoi[position]]))
        source_track.advance(continuation)
        target_track.advance(continuation)
        rollout_sequence.append(pos_to_alg(continuation))

    return steps
