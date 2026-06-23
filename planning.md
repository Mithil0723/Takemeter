# TakeMeter: Planning Document

A fine-tuned text classifier for discourse quality on r/TrueFilm. I wrote this before training the model. The label definitions and edge-case rules below were fixed before I annotated the dataset.

---

## 1. Community

**Chosen community: r/TrueFilm.**

r/TrueFilm is a serious film-discussion subreddit. It isn't a place for star ratings or recommendation requests; it's a place for sustained writing about film. That's what makes it a good fit for a classifier: the discourse varies a lot, both in quality and in kind. One thread can hold a 600-word close reading of Tarkovsky's framing, a one-paragraph "this movie is overrated" assertion, and a top-level post whose only real job is to ask "what does everyone think?"

That variation is what I'm trying to measure. The community already tracks it informally. Commenters call each other out for "surface-level takes" and praise posts for "actually arguing something." So a classifier that learns this distinction is picking up on something the readers there already notice, which is what the project asks for: labels grounded in how the community actually talks, not imposed from outside.

---

## 2. Label Taxonomy

Three labels. Each post gets exactly one. I can state the boundary for each in a single sentence.

### `critique`
The post makes a structured argument about a film's craft, meaning, or effect, backed by specific evidence such as scenes, techniques, or comparisons. The argument would still stand if you removed the opinion framing.

- *Example A:* "Tarkovsky's Stalker: the three protagonists move as three archetypes, Science for the Professor, Art for the Writer, Faith for the Stalker. In front of the Room of Desires, everything halts: the Room does not grant what a person claims to want, but the deepest essence of their being."
- *Example B:* "The ending of The Thing only makes sense thematically if both of them are human. MacReady's chess game mirrors the ending: he beats the alien by destroying the base, but at the cost of his own defeat."

### `opinion`
A confident evaluative claim with little or no supporting argument. The post asserts a position, often a bold or contrarian one, rather than building a case for it.

- *Example A:* "No rating system is equally balanced. There's virtually no difference between a 10 and a 9, only an arbitrary decision of which films you love a bit more."
- *Example B:* "I actually hated this movie, specifically because of how it ends. The ending was so bad that it ruined everything that came before it."

### `discussion_prompt`
The post mainly exists to open a conversation. It asks a question or solicits other people's views, even if the poster has an opinion of their own along the way.

- *Example A:* "Over a decades-long career, Robert Altman directed dozens of movies. Outside the Nashville / McCabe tier, what Altman hidden gem deserves more attention?"
- *Example B:* "Do film schools really teach that there's no such thing as misinterpretation, that every interpretation is fully valid? Question for anyone who's attended one."

---

## 3. Hard Edge Cases

The boundaries aren't always clean. Three ambiguities came up repeatedly. For each, here's the rule I applied while annotating.

### Edge case 1: opinion decorated with one piece of evidence
A post makes a big claim and cites a single scene or stat, but the evidence dresses up the opinion instead of building an argument.

> *"Hereditary is the best horror film of the past decade. The dinner table scene alone does more than most horror films do in two hours."*

**Rule:** If removing the opinion framing leaves a defensible, self-standing claim, it's `critique`. If the evidence is just there to intensify the opinion, it's `opinion`. The Hereditary example is `opinion`; the scene reference is decoration.

### Edge case 2: personal reaction vs. critique
Some posts are intensely personal ("this film is a mirror to my life") but still say something structural about craft. The Piano Teacher and Vertigo posts both land here.

**Rule:** If the post is mostly about the poster's own emotional experience and the craft observations are incidental, it's `opinion`. If the post uses the film's specific techniques to build a reading, even an emotional one, it's `critique`. I labeled the Piano Teacher post `critique` because it reads the held expressionless shots as a structural device. I labeled the Vertigo post `opinion` because it's mostly autobiography.

### Edge case 3: discussion prompt that also argues
A top-level post raises a question but spends several paragraphs asserting a position first. The "Obsession is the Get Out for white people" post does this: it argues against the article and also invites "mature discourse."

**Rule:** Judge by what the post is for. If it would feel incomplete without replies, it's `discussion_prompt`. If the argument is the real content and the invitation is just a closing courtesy, it's `critique` or `opinion`. I labeled the Obsession/Get Out post `discussion_prompt`. The "Amy from Gone Girl is not a feminist" post, which lays out a complete thesis and only invites agreement at the end, I labeled `critique`.

### Other documented decisions
- **Fan fiction** (the "They Live: No More Sleep" continuation story) isn't film discourse at all. I labeled it `opinion` as the least-bad fit and flagged it in the notes. A real deployment would need an `other` bucket; here it's one outlier.
- **Listings and announcements** (the Eraserhead memorabilia auction post) got `discussion_prompt` since the post invites questions, flagged as borderline.

---

## 4. Data Collection Plan

**Source:** Manual collection from public r/TrueFilm threads, both top-level posts and comments. Public content only, nothing behind a login.

**Why I included comments:** r/TrueFilm top-level posts skew toward long essays, which are heavily `critique`. Comments run shorter and more varied, and they supplied most of the `opinion` examples I needed for balance. The dataset has a `source` column (`post` / `comment`) so I can use it during failure analysis. Short comments are a likely source of misclassification, and I want to be able to check that.

**Final distribution (134 examples):**

| Label | Count | Share |
|---|---|---|
| critique | 54 | 40.3% |
| opinion | 50 | 37.3% |
| discussion_prompt | 30 | 22.4% |
| **Total** | **134** | |

By source: 99 posts, 35 comments. Comments gave me 24 of the 50 `opinion` examples, which is the reason I pulled them in.

**On the 200-example requirement:** The spec suggests 200; I'm training on 134. This is a deliberate scope decision under time constraints and not an oversight. I'd rather train on 134 examples I've actually read and hand-corrected than pad the set with rushed annotations. The trade-off is a smaller test set (~20 examples on the 70/15/15 split, roughly 8/7/5 per class), so per-class F1 is coarse-grained. A single misclassified `discussion_prompt` moves its F1 by ~0.15. I read the evaluation numbers with that small-sample caveat in mind.

**Imbalance handling:** No label is over 70% (the spec's hard ceiling) and all three clear 20% (40.3% / 37.3% / 22.4%), so the set is usable as-is without resampling. `discussion_prompt` is the tightest against the 20% floor and the class I expect to be hardest to learn from so few examples.

---

## 5. Evaluation Metrics

Accuracy on its own won't tell me enough, because the classes are imbalanced (40/37/22). A model that always guessed `critique` would score around 40% accuracy and be useless, since it would never catch a single `opinion` or `discussion_prompt`. Accuracy would hide that.

So I'm using:

- **Overall accuracy** as the headline number, compared against the baseline.
- **Per-class precision, recall, and F1.** This is the core measure. F1 per class shows whether the model learned each distinction or just defaulted to the majority class. My success threshold is defined against this.
- **A confusion matrix**, to catch directional confusion. I expect the worst failure to be `critique` getting called `opinion`: the model labeling something `opinion` when it's really `critique`, because the line between an argued claim and an asserted one is the subtlest of the three. The matrix tells me which boundary the model missed and in which direction, which I can act on more easily than a single aggregate score.

---

## 6. Definition of Success

The project's own Milestone 5 guidance gives the threshold, so I'm defining success against the spec instead of picking a number out of the air:

1. **The fine-tuned model clearly beats the zero-shot baseline** (Groq llama-3.3-70b-versatile) on test-set accuracy. If a fine-tuned model only ties or barely edges a zero-shot LLM, the fine-tuning wasn't worth doing.
2. **All three per-class F1 scores hit 0.70 or higher**, which is the spec's stated bar for "the model is learning all distinctions well." If one class lands well below that while the others clear it, probably `discussion_prompt`, the smallest, that's a result I can diagnose, not a pass.

For "good enough to deploy in a real community tool," I'd add one thing: the model should clear both bars above and the confusion matrix shouldn't have one off-diagonal cell dominating the errors. I want the model failing on genuinely hard cases, spread around, rather than failing systematically on one boundary it never learned.

---

## 7. AI Tool Plan

Three places I'm using AI tooling, with disclosure noted where it matters.

### Label stress-testing
Before locking the definitions, I'll hand the label definitions and edge-case rules to an LLM and ask it to write 5-10 posts that sit on the boundary between two labels. If it produces posts I can't classify cleanly under the current rules, I tighten the rules before annotating, not after. Check: every boundary post it generates should map to exactly one label under the rules in sections 2 and 3. If it doesn't, the rule is too loose.

### Annotation assistance (disclosed)
I pre-labeled the first 134 examples with AI assistance (Claude), applying the section 2 definitions. I'm disclosing that here and will disclose it again in the README's AI-usage section. I review and correct every pre-assigned label by hand; pre-labeling speeds things up but doesn't replace reading each post. The `notes` column records anything I changed or flagged on review.

### Failure analysis
After fine-tuning, I'll give the list of misclassified test examples to an LLM and ask it to find systematic patterns: which label pair gets confused most, post length, sarcasm, short or low-information posts. Check: I re-read the actual examples before any pattern goes in the report. The model's claim is a hypothesis, not a finding. Anything that doesn't survive re-reading gets dropped, and I note that I dropped it.

---

*I wrote this before finalizing data collection and before any model training. I'll update it before starting any stretch features.*