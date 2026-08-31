# PatternGraph — Progress Report

_My notes on learning a self-supervised representation of musical patterns/motifs
and getting it to actually score well on the URPattern-Dataset annotated-pattern
probe._

_Last updated: 2026-06-30_

---

## What I'm trying to do

I want a representation of short musical passages where recurring patterns land
near each other in embedding space, and I want to get there without pattern
labels during training (self-supervised). To keep myself honest I evaluate with
the reference URPattern-Dataset protocol (`code/eval.py`) rather than a metric of
my own:

- I embed every note of each annotated piece (per-event embeddings).
- I group the events into the human-annotated pattern spans
  (`Annotated/<piece>/<piece>_ann.tsv`, one line per span:
  `label⇥comma-separated midi_idx`) and mean-pool within each span.
- I fit a 5-fold `LinearSVC` to classify the spans by their pattern label and
  take the mean accuracy across pieces.

The encoder never sees these labels — the probe only measures the frozen
representation. It's the standard linear-probe evaluation, and it's the number my
PI cares about.

## The baselines I'm measuring against

The published URPattern-Dataset / RAModel work gives me several event-embedding
sources, and I ran all of them through the same probe on the same 36 pieces so
the comparison is apples-to-apples:

| method | mean acc | what it is |
|---|---|---|
| `musicbert_base_pretrain_full` | 0.495 | MuPT / MusicBERT event embeddings (base pretrain) |
| `musicbert_pretrain_full` | 0.534 | MuPT / MusicBERT event embeddings (pretrain) |
| `step1` | 0.839 | RAModel graph pretrain, step 1 |
| `step4` | 0.842 | RAModel graph pretrain, step 4 |
| `default` | 0.871 | RAModel graph embeddings |
| `alledges` | 0.875 | RAModel graph embeddings (all edges) |

(I kept the reference CSVs under `old/`.)

## What I tried first (and why I moved on)

My first attempt kept the pretrained PatternGraph encoder **frozen** and trained
a small **projection head** (MLP 128→256→128) on top of it, with contrastive
objectives — SimCLR over rhythm-transform views of a snippet, plus a same-song
variant where two windows from the same piece are positives. I sampled fixed
N-bar windows from a pre-compiled corpus (`compiled_jsonl/`). My longer writeups
from that phase are in `old/MEETING_REPORT.md` and
`old/PROGRESS_REPORT_multibar.md`. What I learned:

- Contrastive training worked really well on *its own* metric: transform
  retrieval hit R@1 ≈ 0.99 and the same-song margins jumped a lot. But I was
  grading myself with a transform/silhouette metric I'd built, **not** the
  reference annotated-pattern probe — so those numbers didn't actually compare to
  anyone else's.
- I chased down a real bug: my graph adapter was clamping every note onset to
  beat 6 and forcing `bar_local=0`, which squashed every multi-bar window into a
  single bar. Once I fixed that (`bar_beats` in `pattern_to_data`), the larger
  windows — 8-bar especially — separated much better.
- After talking it through with my PI, I decided to drop the frozen-encoder +
  projection-head fine-tuning entirely and grade myself only with the reference
  metrics. I'm keeping SimCLR, but applying it to the encoder directly, no head.

Everything from that dead end (the `contrastive/`, `features/`, `eval/` outputs,
the compiled corpus, and the projection-head training/eval/viz scripts) I moved
into `old/` and git-ignored so it's out of the way but not lost.

## What I'm doing now

Two things changed in how I set this up:

1. **I run the whole piece through the GNN once, then slice — not the other way
   around.** Before, I built a separate little graph per window; now I pass the
   entire melody/score through the encoder as one graph so every note's embedding
   is shaped by the whole piece. I only aggregate *afterward*:
   - for evaluation, I pool the node embeddings by annotated pattern span;
   - for training, I slide N-bar windows over those node embeddings.
2. **No projection head.** SimCLR contrasts the encoder outputs directly.

The windowing is a training-side thing (sliding `(1,2,3,4) → (2,3,4,5) → …`)
built over the `jsonl/` melody data — I'm running a 4-bar track and a separate
2-bar track so I can compare them. The evaluation unit stays the human-annotated
span, not a fixed window. Both share the same "full piece → GNN → per-note
embeddings" substrate.

### The evaluation side is working

I wrote `code/extract_annotated_embeddings.py`, which pushes each annotated piece
(all voices and bars, real per-note `part`, measure-based `bar_local`) through
the pretrained encoder and writes per-event embeddings aligned to `midi_idx`
(`Annotated/<piece>/<piece>_patterngraph.npz`). Then `code/eval.py` — which I made
key-configurable and pointed at the local `Annotated/` — runs the reference probe.

Here's where the **frozen pretrained encoder lands, with no contrastive training
yet**:

| method | mean acc |
|---|---|
| MuPT / MusicBERT (best) | 0.534 |
| RAModel `step1` / `step4` | 0.839 / 0.842 |
| **PatternGraph (full-piece GNN, mine)** | **0.851** |
| RAModel `default` / `alledges` | 0.871 / 0.875 |

I'm happy with this as a starting point: my frozen representation already beats
every MuPT/MusicBERT baseline by a wide margin and edges past the RAModel `step`
embeddings, sitting just under the best RAModel graph variants — and this is
*before* any SimCLR training. That gap is exactly the headroom I want the
contrastive stage to close.

## What's left

1. Rewrite `code/train_contrastive.py` for the new setup: full melody → GNN once
   → slide windows over the node embeddings, drop the projection head, SimCLR on
   the encoder directly, and read from `jsonl/` instead of `compiled_jsonl/`.
2. Keep the two window tracks (4-bar and 2-bar) separate so I can compare their
   probe scores.
3. Re-run the reference probe after training and see how much I gain over the
   0.851 frozen baseline.
4. Handle non-4/4 material on the training side (the evaluation already uses real
   bar numbers).

---

## Repo layout (I only commit the code)

- `code/` — the whole pipeline: data build, the encoder graph adapter, feature
  extraction, contrastive training, the annotated-embedding extraction, the
  reference eval, and viz. This is the only thing I commit.
- The data, checkpoints, embeddings, and derived outputs are git-ignored and live
  locally: `Annotated/`, `melody_midi/`, `jsonl/`, `checkpoints/`, `full.json`.
- `old/` — my earlier renditions, prior reports, and one-off job files
  (git-ignored; I kept them around in case I need to look back).
