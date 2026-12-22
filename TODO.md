# Experiments left to do

Results so far are summarised in `reports/0-summary.md`.

## 1. Write up the persistence experiment

`scripts/board_flip_persistence_test.py` (synthetic model, synthetic games,
600 positions, layer 5, single-cell flip) keeps Nanda's board-flip edit in the
context for the whole rollout. Result: the edit moves 2.40pp of probability
onto B'-only moves at step 0 and 0.01pp (0% retained) at every later step,
even though the edited activation stays readable through attention. The top-1
move was B'-only in 1 of 600 positions.

To do: a report section in `reports/3` and `reports/0-summary.md`.

## 2. Extend the persistence experiment

- more flipped cells (`--n-flips` 2–5)
- the championship model on championship games
- Li's gradient-descent intervention, including the unnatural benchmark

## 3. Representation-alignment attack on Yuan et al. (2025)

Question: does a model that only predicts the board (and does not play Othello)
align with OthelloGPT as well as two OthelloGPTs align with each other? If so,
high MUSE alignment is not evidence of a world model.

Code exists, nothing has been run:

1. `scripts/train_board_predictor.py` → `ckpts/board_predictor.pt`
2. `scripts/extract_gpt_board_predictor_embeddings.py` (board predictor vs OthelloGPT)
3. `scripts/extract_gpt_gpt_embeddings.py` (synthetic vs championship OthelloGPT, the ceiling)
4. MUSE alignment (needs a local clone of facebookresearch/MUSE in `muse/`)
5. `scripts/eval_representation_alignment.py` (test-pair cosine similarity plus a shuffled-pairs floor)

## 4. Probe accuracy by flip history

Question: does the board probe read what the model computes, or what is already
visible in the move sequence? `scripts/probe_flip_analysis.py` splits per-layer
probe accuracy into cells never flipped (owner follows from move parity) and
cells flipped at least once (owner needs the flips worked out). High
flipped-cell accuracy already at layer 0 would mean the probe reads the input,
not the model's computation.

To do: train all-layer probes with `scripts/train_board_probes.py`
(→ `data/board_probes_all_layers.pt`), then run the analysis on both models.

## 5. Trichrome intervention follow-ups (`reports/2`)

- intervene on layers 4–7 only, to steer rather than destroy predictions
- sweep alpha (0.25, 0.5)

## 6. Li's unnatural benchmark

Our post-intervention top-N error is 0.158 against Li's reported 0.06. Work out
Li's exact construction of unnatural positions (likely multi-cell flips) and
re-run.

## 7. README

Describe the repository, the data and checkpoints it expects, and how to run
`run_experiments.sh`.
