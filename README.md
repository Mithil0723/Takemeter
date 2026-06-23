# TakeMeter

A fine-tuned text classifier for discourse quality on **r/TrueFilm**. It sorts posts and comments into three kinds of contribution the community already tracks informally: structured `critique`, asserted `opinion`, and conversation-opening `discussion_prompt`.

The full design rationale (community choice, label definitions, edge-case rules, data plan, metrics, and success criteria) is in [planning.md](planning.md), written before any annotation or training.

## Labels

| Label | One-line definition |
|---|---|
| `critique` | Structured argument about a film's craft, meaning, or effect, backed by specific evidence. The argument stands without the opinion framing. |
| `opinion` | Confident evaluative claim with little or no supporting argument. |
| `discussion_prompt` | Post exists mainly to open a conversation; asks a question or solicits other views. |

Full definitions and the three hard edge-case rules are in [planning.md](planning.md) sections 2-3.

## Dataset

- File: [takemeter_dataset.csv](takemeter_dataset.csv), columns `text, label, source, notes`.
- Source: manual collection from public r/TrueFilm threads (posts and comments).
- Size: **134** examples (critique 54 / opinion 50 / discussion_prompt 30); 99 posts, 35 comments. I included comments to balance the `opinion` class (see planning.md section 4).
- This is below the project's 200-example guideline. It was a deliberate scope decision given time constraints. The class balance still holds comfortably: 40.3% / 37.3% / 22.4%, with every class inside the 20-70% bounds. The cost of that decision shows up directly in the results below.

## How to reproduce

The notebook runs locally in Jupyter. No Colab account or upload step needed.

1. Put your Groq key in a `.env` file in this directory:
   ```
   echo 'GROQ_API_KEY=your_key_here' > .env
   ```
2. Open [`ai201_project3_takemeter_starter_clean.ipynb`](ai201_project3_takemeter_starter_clean.ipynb) in Jupyter.
3. Run the cells top to bottom. The notebook reads `takemeter_dataset.csv` directly, picks up the key from `.env`, and detects your device (MPS, CUDA, or CPU) automatically.

The notebook fine-tunes `distilbert-base-uncased`, runs the `llama-3.3-70b-versatile` zero-shot baseline, and writes `confusion_matrix.png` and `evaluation_results.json`. The training cell pins a random seed (`SEED = 0`) and uses dataset-appropriate hyperparameters (5 epochs, batch 8, warmup 2) rather than the starter defaults; the cell comments explain why the defaults break at this dataset size.

## Evaluation report

These numbers come from running the notebook end-to-end locally on Apple Silicon (MPS): DistilBERT fine-tuned for 5 epochs, batch size 8, learning rate 2e-5, warmup 2 steps, **random seed pinned to 0**. The test set is 21 examples, a 70/15/15 stratified split of the 134 total. The notebook as committed reproduces these settings.

> **Why a pinned seed and non-default hyperparameters.** Two things had to be fixed before the fine-tuned numbers meant anything. First, the starter defaults (`warmup_steps=50`, `batch_size=16`, 3 epochs) assume ~200 examples. At 134 examples on a 70/15/15 split that is only ~18 training steps, and a 50-step warmup means the learning rate never reaches 2e-5 — the model stays essentially untrained and collapses to one class (~0.38-0.43 accuracy). Dropping to batch 8 / warmup 2 / 5 epochs recovers learning. Second, even after that fix the result is dominated by the training seed (see *Reproducibility & variance*), so the seed is pinned and the full range is reported instead of a single cherry-picked number.

| Model | Test accuracy |
|---|---|
| Zero-shot baseline (Groq `llama-3.3-70b-versatile`) | **0.667** |
| Fine-tuned DistilBERT (seed 0, representative) | 0.524 |
| Fine-tuned DistilBERT (8-seed range) | 0.429 – 0.619 |

The fine-tuned model **loses to the zero-shot baseline**, and this holds at every seed tested: even the best of 8 seeds (0.619) stays below the baseline's 0.667.

**Per-class metrics, fine-tuned model (seed 0):**

| Label | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| critique | 0.50 | 0.89 | **0.64** | 9 |
| opinion | 0.60 | 0.38 | 0.46 | 8 |
| discussion_prompt | 0.00 | 0.00 | **0.00** | 4 |

**Per-class metrics, Groq baseline:**

| Label | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| critique | 1.00 | 0.33 | 0.50 | 9 |
| opinion | 0.53 | 1.00 | **0.70** | 8 |
| discussion_prompt | 1.00 | 0.75 | **0.86** | 4 |

**Confusion matrix (fine-tuned model, seed 0):**

![Confusion matrix](confusion_matrix.png)

| | Predicted: critique | Predicted: opinion | Predicted: discussion_prompt |
|---|---|---|---|
| **True: critique** | 8 | 1 | 0 |
| **True: opinion** | 5 | 3 | 0 |
| **True: discussion_prompt** | 3 | 1 | 0 |

_Reading the matrix:_ The model predicted `critique` for **16 of 21** test examples and `discussion_prompt` for **none**. `critique` recall is high (8/9) but its precision is only 0.50, because `opinion` (5 of 8) and `discussion_prompt` (3 of 4) both bleed into it. All 4 `discussion_prompt` examples were misclassified — the class is never predicted at all. Note this seed over-predicts `critique`; the broken-default run over-predicted `opinion`. The direction of the collapse is set by initialization, not by a boundary the model actually learned.

### Reproducibility & variance

The single most important caveat: **at this dataset size the fine-tuned result is dominated by the training seed, not by the model or the data.** Running the notebook's exact configuration across 8 seeds (same fixed test split):

| Seed | 42 | 0 | 1 | 2 | 3 | 7 | 13 | 123 |
|---|---|---|---|---|---|---|---|---|
| Accuracy | 0.571 | 0.524 | 0.524 | 0.524 | 0.524 | 0.524 | 0.619 | 0.429 |

Range 0.429-0.619, mean 0.530, median 0.524, std 0.050. Five of eight seeds land at exactly 0.524, so that is the representative value reported above. `discussion_prompt` F1 is **0.00 in all eight seeds** — that failure is structural, not noise. The best seed (0.619, with critique F1 0.73 / opinion 0.62) is the top of the distribution and still below the baseline. Any single fine-tuned accuracy number from this dataset should be read as one draw from a ~0.19-wide band.

> An earlier version of this report led with 0.619 as the headline fine-tuned accuracy. That figure is real, but it is the best of eight seeds, not a typical run. The report now leads with the median (0.524) and shows the full range.

### Definition of success (from planning.md section 6)

1. **Fine-tuned model clearly beats the zero-shot baseline on accuracy:** Not met. 0.524 vs. 0.667, and the fine-tuned model loses at every seed tested (best 0.619 < 0.667). The two have opposite weaknesses: the baseline handles `discussion_prompt` well (F1 0.86) and is conservative on `critique` (recall 0.33); the fine-tuned model over-predicts `critique` and never predicts `discussion_prompt` at all.
2. **All three per-class F1 >= 0.70:** Not met. `critique` 0.64, `opinion` 0.46, `discussion_prompt` 0.00 — none clear the bar at seed 0. (The baseline meets it for `opinion` and `discussion_prompt`, but not `critique`.)
3. **No single off-diagonal cell dominates:** Not met. The `opinion`→`critique` cell holds 5 of the 10 errors (50%), and the entire `critique` prediction column is over-weighted.

All three failures trace back to the tiny dataset. `discussion_prompt` had ~21 training and 4 test examples; at that scale it is never learned, in any seed. `critique`/`opinion` is learnable in principle, but the boundary the model settles on is set by initialization — which is why the seed swings accuracy by ~19 points. Expanding the dataset to 200+ examples, with `discussion_prompt` prioritized as planning.md section 4 specifies, is the clearest lever.

### Error analysis

Three misclassified examples from the seed-0 run, re-read from the test set:

**Error 1: `discussion_prompt` predicted as `critique`**
> *"Will there be another 2D animated drama film that gets the same level of praise as Tangles at next year's Cannes in 2027?"*

True: `discussion_prompt`. Predicted: `critique` (conf. 0.37). The post is a pure question with no argument and no evidence. The model defaulted to `critique` — the class it over-predicts at this seed. Having never learned `discussion_prompt`, it had no real signal to act on, so the prediction is a fallback rather than a response to anything in the text.

**Error 2: `critique` predicted as `opinion`**
> *"I've been thinking about the reactions to any kind of critique with a specific counterargument: 'So what? You were expecting a Citizen Kane? It's supposed to be bad! You just hate fun!' No one hates fun..."*

True: `critique`. Predicted: `opinion` (conf. 0.41). This is the exact edge case planning.md section 3 flagged: a `critique` written in a casual, opinionated voice. The post builds a structural argument — that audience-defense rhetoric works as a mechanism to shut down discourse — rather than just asserting a position. The informal register pulled the model toward `opinion`.

**Error 3: `opinion` predicted as `critique`**
> *"Travis Knight's adaptation of Masters of the Universe is a very much superior, better, and most of all faithful adaptation. Nicholas Galitzine plays Adam/He-Man to a perfect tee."*

True: `opinion`. Predicted: `critique` (conf. 0.53) — the model's highest-confidence error. Two specific claims, superiority and casting, with no argument behind either. The model read named-entity specificity as a marker of `critique`. This maps straight onto the planning.md section 3 edge case: evidence that dresses up an opinion instead of building an argument.

Across all three, note the low confidence (0.37-0.53). The whole model runs at 0.36-0.55 confidence — barely above the 0.33 three-class chance floor — which is what an under-trained classifier on ~90 examples looks like.

### Sample classifications

| Post (truncated) | True label | Predicted | Confidence |
|---|---|---|---|
| "The ending of The Thing only makes sense thematically if both of them are human..." | critique | critique | 0.54 |
| "Will there be another 2D animated drama film that gets the same level of praise..." | discussion_prompt | critique | 0.37 |
| "I've been thinking about the reactions to any kind of critique with a specific counterargument..." | critique | opinion | 0.41 |
| "Travis Knight's adaptation of Masters of the Universe is a very much superior..." | opinion | critique | 0.53 |
| "I'd argue the complete opposite. This is the TikTok era..." | opinion | opinion | 0.39 |

The first and last rows are correct. The model reliably catches clearly-argued `critique` posts (8 of 9) and the occasional plainly-asserted `opinion`. Everything in between — questions, casually-argued critiques, specific-sounding opinions — collapses toward `critique`.

### What the model learned vs. what was intended

I intended the boundary to be argumentative structure: does the post build a case or assert a position? What the model actually learned is a weak surface-register signal, and not even a stable one. At seed 0 it treats specificity and analytical language as `critique` and over-applies that label; under the same setup other seeds tilt toward `opinion` instead. It never settled on a reliable decision boundary — which class it over-predicts is decided by initialization, not by signal in the text.

The `discussion_prompt` class was never learned, in any seed. With only ~21 training examples after the split, the model saw too few question-structured posts to catch the pattern, and the class shares surface features with both others (a `discussion_prompt` can be casual like an `opinion` or analytical like a `critique`). It fell back to predicting whichever class that seed favored.

### Spec reflection

The spec's Milestone 5 guidance on reading evaluation output was the single most useful section. Having the F1 interpretation spelled out, like "high precision, low recall means the model is conservative," made rows like `discussion_prompt` (precision 0.00, recall 0.00) read as a specific failure mode instead of just a bad number.

The main divergence was dataset size. The spec treats 200 examples as a floor; I trained on 134 after deciding hand-reviewed examples beat a padded set. The seed sweep is the cost of that trade-off made visible: with a 4-example `discussion_prompt` test slice and a ~90-example training set, per-class metrics are nearly uninterpretable and overall accuracy swings ~19 points on the seed alone. The honest takeaway is not a single accuracy number but the shape of the failure — `discussion_prompt` unlearnable at this scale, `critique`/`opinion` learnable but unstable.

## AI-usage disclosure

Per planning.md section 7, AI tooling was used in these places:

- **Label stress-testing:** an LLM generated boundary posts to pressure-test the label definitions before annotation.
- **Annotation assistance (Claude):** the examples were pre-labeled with Claude applying the section 2 definitions. I reviewed and corrected every label by hand, recording changes in the `notes` column.
- **Failure analysis:** an LLM surfaced candidate error patterns from the misclassified test examples. I re-verified each pattern against the actual examples before including it.
- **Evaluation re-run and reporting (Claude Code):** the notebook was executed end-to-end, the broken-warmup hyperparameters were corrected, the training seed was pinned, an 8-seed variance sweep was run, and this evaluation report was revised to match the reproduced numbers (the earlier 0.619 headline was replaced with the median and full range).

The notebook scaffolding (`LABEL_MAP`, the Groq classification prompt) and this README were drafted with Claude Code.
