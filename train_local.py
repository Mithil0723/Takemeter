"""Local training script — mirrors the Colab notebook exactly.

Produces:
  confusion_matrix.png
  evaluation_results.json

Usage:
    python3 train_local.py [--groq-key YOUR_KEY]

If --groq-key is omitted the baseline section is skipped and baseline metrics
are recorded as null.
"""

import argparse
import json
import os
import sys
import time
import warnings

# Load .env if present (python-dotenv not required — manual parse is enough)
_env_path = os.path.join(os.path.dirname(__file__), ".env")
if os.path.exists(_env_path):
    with open(_env_path) as _f:
        for _line in _f:
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _k, _v = _line.split("=", 1)
                os.environ.setdefault(_k.strip(), _v.strip())
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from datasets import Dataset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

# ── Config ─────────────────────────────────────────────────────────────────

CSV_PATH   = "takemeter_dataset.csv"
MODEL_NAME = "distilbert-base-uncased"

LABEL_MAP = {
    "critique":          0,
    "opinion":           1,
    "discussion_prompt": 2,
}
ID_TO_LABEL = {v: k for k, v in LABEL_MAP.items()}
NUM_LABELS  = len(LABEL_MAP)

SYSTEM_PROMPT = """
You are classifying posts and comments from r/TrueFilm, a serious film-discussion
subreddit. Assign each post to exactly one of the following three categories.

critique: The post makes a structured argument about a film's craft, meaning, or
effect, backed by specific evidence such as scenes, techniques, or comparisons.
The argument would still stand if you removed the opinion framing.
Example: "The ending of The Thing only makes sense thematically if both of them are human. MacReady's chess game mirrors the ending: he beats the alien by destroying the base, but at the cost of his own defeat."

opinion: A confident evaluative claim with little or no supporting argument. The
post asserts a position, often a bold or contrarian one, rather than building a
case for it. A single scene or stat cited only to intensify the claim is still
opinion, not critique.
Example: "I actually hated this movie, specifically because of how it ends. The ending was so bad that it ruined everything that came before it."

discussion_prompt: The post mainly exists to open a conversation. It asks a
question or solicits other people's views, even if the poster has an opinion of
their own along the way. If the post would feel incomplete without replies, it is
discussion_prompt.
Example: "Over a decades-long career, Robert Altman directed dozens of movies. Outside the Nashville / McCabe tier, what Altman hidden gem deserves more attention?"

Respond with ONLY the label name. Do not explain your reasoning.

Valid labels:
critique
opinion
discussion_prompt
"""


# ── Helpers ────────────────────────────────────────────────────────────────

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(labels, predictions)}


def classify_with_groq(client, text):
    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": f"Classify this post:\n\n{text}"},
            ],
            temperature=0,
            max_tokens=20,
        )
        raw = response.choices[0].message.content.strip().lower()
        for label in sorted(LABEL_MAP, key=len, reverse=True):
            if raw == label or label in raw:
                return label
        return None
    except Exception as e:
        print(f"  API error: {e}")
        return None


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--groq-key", default=os.environ.get("GROQ_API_KEY"))
    args = parser.parse_args()

    device = (
        "mps"  if torch.backends.mps.is_available() else
        "cuda" if torch.cuda.is_available()         else
        "cpu"
    )
    print(f"Device: {device}")

    # ── 1. Load dataset ────────────────────────────────────────────────────
    df = pd.read_csv(CSV_PATH)
    print(f"Loaded {len(df)} examples")
    print(df["label"].value_counts().to_string())

    df["label_id"] = df["label"].map(LABEL_MAP)
    df = df.dropna(subset=["label_id"])
    df["label_id"] = df["label_id"].astype(int)

    # ── 2. Split (70 / 15 / 15, stratified) ───────────────────────────────
    train_df, temp_df = train_test_split(
        df, test_size=0.30, random_state=42, stratify=df["label_id"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=42, stratify=temp_df["label_id"]
    )
    train_df = train_df.reset_index(drop=True)
    val_df   = val_df.reset_index(drop=True)
    test_df  = test_df.reset_index(drop=True)
    print(f"\nSplit — train:{len(train_df)}  val:{len(val_df)}  test:{len(test_df)}")
    print("Test distribution:")
    print(test_df["label"].value_counts().to_string())

    # ── 3. Tokenize ────────────────────────────────────────────────────────
    print(f"\nLoading tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize(examples):
        return tokenizer(examples["text"], truncation=True, max_length=256)

    def make_dataset(df_split):
        ds = Dataset.from_pandas(
            df_split[["text", "label_id"]].rename(columns={"label_id": "labels"})
        )
        return ds.map(tokenize, batched=True)

    train_dataset = make_dataset(train_df)
    val_dataset   = make_dataset(val_df)
    test_dataset  = make_dataset(test_df)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    print("Tokenization complete")

    # ── 4. Fine-tune ───────────────────────────────────────────────────────
    print(f"\nLoading model: {MODEL_NAME}")
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS,
        id2label=ID_TO_LABEL,
        label2id=LABEL_MAP,
    )

    # Hyperparameter note: the notebook defaults (batch=16, warmup=50, epochs=3)
    # assume a ~200-example dataset (~35 total steps). At 134 examples we have
    # only 18 steps with batch=16, so warmup=50 means the LR never reaches its
    # target and the model collapses. Fixes: smaller batch (more steps), fewer
    # warmup steps, extra epochs to compensate for the small dataset.
    training_args = TrainingArguments(
        output_dir="./takemeter-model",
        num_train_epochs=5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=32,
        learning_rate=2e-5,
        weight_decay=0.01,
        warmup_steps=2,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        logging_steps=5,
        report_to="none",
        use_mps_device=(device == "mps"),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    print("\nFine-tuning (3 epochs)...")
    trainer.train()
    print("Fine-tuning complete")

    # ── 5. Evaluate fine-tuned model ───────────────────────────────────────
    print("\nRunning inference on test set...")
    ft_output    = trainer.predict(test_dataset)
    ft_pred_ids  = np.argmax(ft_output.predictions, axis=-1)
    ft_true_ids  = ft_output.label_ids
    ft_probs     = torch.nn.functional.softmax(
        torch.tensor(ft_output.predictions), dim=-1
    ).numpy()

    ft_accuracy  = accuracy_score(ft_true_ids, ft_pred_ids)
    label_names  = [ID_TO_LABEL[i] for i in range(NUM_LABELS)]

    print(f"\nFine-tuned model accuracy: {ft_accuracy:.3f}")
    print("\nPer-class metrics (fine-tuned):")
    ft_report = classification_report(
        ft_true_ids, ft_pred_ids, target_names=label_names,
        zero_division=0, output_dict=True
    )
    print(classification_report(
        ft_true_ids, ft_pred_ids, target_names=label_names, zero_division=0
    ))

    # Confusion matrix
    cm = confusion_matrix(ft_true_ids, ft_pred_ids)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_names)
    fig, ax = plt.subplots(figsize=(7, 5))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Fine-Tuned Model — Confusion Matrix (Test Set)")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.close()
    print("Saved: confusion_matrix.png")

    # Wrong predictions
    wrong_idx = np.where(ft_pred_ids != ft_true_ids)[0]
    print(f"\nWrong predictions: {len(wrong_idx)} / {len(ft_true_ids)}\n")
    for i, idx in enumerate(wrong_idx[:15]):
        text       = test_df.iloc[idx]["text"]
        true_label = ID_TO_LABEL[ft_true_ids[idx]]
        pred_label = ID_TO_LABEL[ft_pred_ids[idx]]
        confidence = ft_probs[idx][ft_pred_ids[idx]]
        print(f"--- #{i+1} ---")
        print(f"Text:      {text[:200]}{'...' if len(text) > 200 else ''}")
        print(f"True:      {true_label}")
        print(f"Predicted: {pred_label}  (confidence: {confidence:.2f})")
        print()

    # ── 6. Groq baseline ───────────────────────────────────────────────────
    bl_accuracy = None
    bl_report   = None

    if args.groq_key:
        from groq import Groq
        client = Groq(api_key=args.groq_key)
        print(f"Running baseline on {len(test_df)} examples...")
        baseline_preds = []
        for i, (_, row) in enumerate(test_df.iterrows()):
            pred = classify_with_groq(client, row["text"])
            baseline_preds.append(pred)
            if (i + 1) % 10 == 0:
                print(f"  {i+1}/{len(test_df)} complete...")
            time.sleep(0.1)

        none_count = baseline_preds.count(None)
        if none_count:
            print(f"\n⚠️  {none_count} unparseable responses")

        valid = [
            (p, t) for p, t in zip(baseline_preds, test_df["label_id"])
            if p is not None
        ]
        bl_pred_ids = [LABEL_MAP[p] for p, _ in valid]
        bl_true_ids = [t for _, t in valid]
        bl_accuracy = accuracy_score(bl_true_ids, bl_pred_ids)
        bl_report   = classification_report(
            bl_true_ids, bl_pred_ids, target_names=label_names,
            zero_division=0, output_dict=True
        )
        print(f"\nBaseline accuracy: {bl_accuracy:.3f}  "
              f"({len(valid)}/{len(test_df)} parseable)")
        print("\nPer-class metrics (baseline):")
        print(classification_report(
            bl_true_ids, bl_pred_ids, target_names=label_names, zero_division=0
        ))
    else:
        print("\nGroq key not provided — skipping baseline. "
              "Pass --groq-key KEY or set GROQ_API_KEY env var.")

    # ── 7. Results comparison + export ────────────────────────────────────
    print("\n" + "=" * 50)
    print("RESULTS COMPARISON")
    print("=" * 50)
    print(f"{'Model':<35} {'Accuracy':>8}")
    print("-" * 45)
    if bl_accuracy is not None:
        print(f"{'Zero-shot baseline (Groq)':<35} {bl_accuracy:>8.3f}")
    else:
        print(f"{'Zero-shot baseline (Groq)':<35} {'skipped':>8}")
    print(f"{'Fine-tuned DistilBERT':<35} {ft_accuracy:>8.3f}")

    results = {
        "baseline_accuracy":  round(bl_accuracy, 4) if bl_accuracy is not None else None,
        "finetuned_accuracy": round(ft_accuracy, 4),
        "improvement":        round(ft_accuracy - bl_accuracy, 4) if bl_accuracy is not None else None,
        "test_set_size":      len(test_df),
        "label_map":          LABEL_MAP,
        "model":              MODEL_NAME,
        "per_class_finetuned": {
            lbl: {
                "precision": round(ft_report[lbl]["precision"], 3),
                "recall":    round(ft_report[lbl]["recall"],    3),
                "f1":        round(ft_report[lbl]["f1-score"],  3),
            }
            for lbl in label_names
        },
    }
    if bl_report:
        results["per_class_baseline"] = {
            lbl: {
                "precision": round(bl_report[lbl]["precision"], 3),
                "recall":    round(bl_report[lbl]["recall"],    3),
                "f1":        round(bl_report[lbl]["f1-score"],  3),
            }
            for lbl in label_names
        }

    with open("evaluation_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved: evaluation_results.json")


if __name__ == "__main__":
    main()
