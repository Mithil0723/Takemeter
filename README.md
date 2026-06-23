# TakeMeter

A fine-tuned text classifier for discourse quality on **r/TrueFilm**. It sorts
posts and comments into three kinds of contribution the community already tracks
informally: structured `critique`, asserted `opinion`, and conversation-opening
`discussion_prompt`.

The full design rationale — community choice, label definitions, edge-case
rules, data plan, metrics, and success criteria — is in
[planning.md](planning.md), written before any annotation or training.

## Labels

| Label | One-line definition |
|---|---|
| `critique` | Structured argument about a film's craft, meaning, or effect, backed by specific evidence. The argument stands without the opinion framing. |
| `opinion` | Confident evaluative claim with little or no supporting argument. |
| `discussion_prompt` | Post exists mainly to open a conversation — asks a question or solicits other views. |

Full definitions and the three hard edge-case rules are in [planning.md](planning.md) §2–§3.

## Dataset

- File: [takemeter_dataset.csv](takemeter_dataset.csv) — columns `text, label, source, notes`.
- Source: manual collection from public r/TrueFilm threads (posts and comments).
- Size: **134** examples (critique 54 / opinion 50 / discussion_prompt 30);
  99 posts, 35 comments. Comments were included to balance the `opinion` class
  (see planning.md §4).
- This is below the project's 200-example guideline — a deliberate scope
  decision given time constraints. Class balance still holds comfortably
  (40.3% / 37.3% / 22.4%, every class inside the 20–70% bounds).

Run `python validate_dataset.py` before training to check class bounds (every
class ≥ 20%, none > 70%), label validity, and duplicate text (leakage risk).
It also flags the sub-200 count as a warning.

## How to reproduce

1. Open [`ai201_project3_takemeter_starter_clean.ipynb`](ai201_project3_takemeter_starter_clean.ipynb)
   in Google Colab. Set **Runtime → Change runtime type → T4 GPU**.
2. Add your `GROQ_API_KEY` in the Colab Secrets panel (🔑).
3. Run all cells. Upload `takemeter_dataset.csv` when prompted.
4. The notebook fine-tunes `distilbert-base-uncased` (3 epochs), runs the
   `llama-3.3-70b-versatile` zero-shot baseline, and exports
   `confusion_matrix.png` and `evaluation_results.json`.

Hyperparameters are the starter defaults (3 epochs, lr 2e-5, batch 16); no
changes were made.

## Evaluation report

Training and evaluation were run locally using `train_local.py` (MPS GPU,
5 epochs, batch size 8, lr 2e-5, warmup 2 steps). The test set is 21 examples
(70/15/15 stratified split of 134 total).

| Model | Test accuracy |
|---|---|
| Zero-shot baseline (Groq `llama-3.3-70b-versatile`) | **0.667** |
| Fine-tuned DistilBERT | 0.619 |

**Per-class metrics — fine-tuned model:**

| Label | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| critique | 0.70 | 0.78 | **0.74** | 9 |
| opinion | 0.55 | 0.75 | 0.63 | 8 |
| discussion_prompt | 0.00 | 0.00 | **0.00** | 4 |

**Per-class metrics — Groq baseline:**

| Label | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| critique | 1.00 | 0.33 | 0.50 | 9 |
| opinion | 0.53 | 1.00 | **0.70** | 8 |
| discussion_prompt | 1.00 | 0.75 | **0.86** | 4 |

**Confusion matrix (fine-tuned model):**

![Confusion matrix](confusion_matrix.png)

_Reading of the matrix:_ All 4 `discussion_prompt` examples were
misclassified — 3 as `opinion`, 1 as `critique`. The model never predicted
`discussion_prompt` at all on the test set. The `critique`/`opinion` boundary
performed reasonably well: 7 of 9 `critique` examples were called correctly
and 6 of 8 `opinion` examples were called correctly, with symmetric confusion
in both directions (2 `critique` → `opinion` and 2 `opinion` → `critique`).

### Definition of success (from planning.md §6)

1. **Fine-tuned model clearly beats the zero-shot baseline on accuracy** —
   **Not met.** The fine-tuned model scored 0.619 vs. 0.667 for the Groq
   baseline. The models have complementary failure modes: the fine-tuned model
   is stronger on `critique` (F1 0.74 vs. 0.50) but completely misses
   `discussion_prompt` (F1 0.00 vs. 0.86).

2. **All three per-class F1 ≥ 0.70** — **Partially met.** `critique` clears
   the bar (0.74). `opinion` (0.63) and `discussion_prompt` (0.00) do not.

3. **No single off-diagonal cell dominates** — **Not met.** The
   `discussion_prompt → opinion` cell accounts for 3 of the 8 errors (38%).

The primary driver of all three failures is the `discussion_prompt` class:
only ~20 training examples after the 70% split, and only 4 test examples.
At that scale, a single misclassified test example moves F1 by ~25 points.
Expanding the dataset to 200+ examples (with `discussion_prompt` prioritized,
as planning.md §4 specifies) is the clearest lever.

A secondary factor was a hyperparameter mismatch: the notebook defaults
(`warmup_steps=50`, `batch_size=16`) assume a ~200-example dataset. At 134
examples with a 70/15/15 split, those settings produce only 18 total training
steps — warmup consumed the entire run. The fix applied here (batch 8, warmup
2, 5 epochs) recovered learning but cannot substitute for more data.

### Error analysis

Three misclassified examples, re-read from the test set:

**Error 1 — `discussion_prompt` → `opinion`**
> *"Will there be another 2D animated drama film that gets the same level of
> praise as Tangles at next year's Cannes in 2027?"*

True: `discussion_prompt`. Predicted: `opinion` (conf. 0.40). The post is a
pure question — no evaluative claim at all. The model likely keyed on the
implied positive evaluation of *Tangles* and treated that as the primary
signal. This is a surface-level cue failure: the post's structure (a
yes/no question soliciting community speculation) is the relevant signal, not
the sentiment of a noun phrase within it.

**Error 2 — `critique` → `opinion`**
> *"I've been thinking about the reactions to any kind of critique with a
> specific counterargument: 'So what? You were expecting a Citizen Kane?
> It's supposed to be bad! You just hate fun!' No one hates fun…"*

True: `critique`. Predicted: `opinion` (conf. 0.46). This is the exact
edge case planning.md §3 flagged: `critique` packaged in a conversational,
opinionated tone. The post builds a structural argument (audience-defense
rhetoric as a mechanism that shuts down discourse) rather than just asserting
a position — but the informal register pulled the model toward `opinion`. On
re-reading, the structural claim is clear; the model missed the argumentative
intent behind the rhetoric.

**Error 3 — `opinion` → `critique`**
> *"Travis Knight's adaptation of Masters of the Universe is a very much
> superior, better, and most of all faithful adaptation. Nicholas Galitzine
> plays Adam/He-Man to a perfect tee."*

True: `opinion`. Predicted: `critique` (conf. 0.55). Two specific claims
(superiority, casting choice) with zero supporting argument. The model appears
to have treated named-entity specificity as a marker of `critique`. This maps
directly to the planning.md §3 edge case: *"evidence that dresses up the
opinion instead of building an argument."* The claims would collapse without
the opinion framing — there is no argument to extract.

## AI-usage disclosure

Per planning.md §7, AI tooling was used in three places:

- **Label stress-testing** — boundary posts generated by an LLM to pressure-test
  the label definitions before annotation.
- **Annotation assistance (Claude)** — the examples were pre-labeled with
  Claude applying the §2 definitions; every label was reviewed and corrected by
  hand, with changes recorded in the `notes` column.
- **Failure analysis** — an LLM was used to surface candidate error patterns
  from the misclassified test examples; each pattern was re-verified against the
  actual examples before inclusion.

Notebook scaffolding (`LABEL_MAP`, the Groq classification prompt), the
`validate_dataset.py` checks, and this README were drafted with Claude Code.
