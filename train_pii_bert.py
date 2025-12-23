#!/usr/bin/env python3
"""Train PII-BERT on Chief Resident corpus (span format)."""

import json
from pathlib import Path
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    TrainingArguments,
    Trainer,
    DataCollatorForTokenClassification,
)
import numpy as np

# Config
BASE_MODEL = "bert-base-uncased"
OUTPUT_DIR = Path("./pii_bert_model")
TRAIN_FILE = Path("./train.jsonl")
VAL_FILE = Path("./val.jsonl")
EPOCHS = 3
BATCH_SIZE = 16
LEARNING_RATE = 2e-5

def load_jsonl(path):
    """Load JSONL file."""
    data = []
    with open(path) as f:
        for line in f:
            data.append(json.loads(line))
    return data

def main():
    print("=" * 60)
    print("PII-BERT TRAINING")
    print("=" * 60)
    
    # Load data
    print("\n[1] Loading data...")
    train_data = load_jsonl(TRAIN_FILE)
    val_data = load_jsonl(VAL_FILE)
    print(f"    Train: {len(train_data)} samples")
    print(f"    Val: {len(val_data)} samples")
    
    # Extract all unique labels
    all_labels = set()
    for item in train_data + val_data:
        for ent in item.get("entities", []):
            all_labels.add(ent["label"])
    
    print(f"    Entity types: {sorted(all_labels)}")
    
    # Build BIO label set
    bio_labels = ["O"]
    for label in sorted(all_labels):
        bio_labels.append(f"B-{label}")
        bio_labels.append(f"I-{label}")
    
    label2id = {l: i for i, l in enumerate(bio_labels)}
    id2label = {i: l for l, i in label2id.items()}
    print(f"    BIO labels: {len(bio_labels)}")
    
    # Load tokenizer
    print("\n[2] Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    
    def tokenize_and_align(batch):
        """Tokenize text and align entity labels to tokens."""
        tokenized = tokenizer(
            batch["text"],
            truncation=True,
            max_length=512,
            padding=False,
            return_offsets_mapping=True,
        )
        
        all_labels = []
        
        for idx in range(len(batch["text"])):
            offsets = tokenized["offset_mapping"][idx]
            entities = batch["entities"][idx] or []
            
            # Sort entities by start position
            entities = sorted(entities, key=lambda x: x["start"])
            
            token_labels = []
            for token_idx, (start, end) in enumerate(offsets):
                if start == end:
                    # Special token [CLS], [SEP], [PAD]
                    token_labels.append(-100)
                    continue
                
                # Find if this token overlaps with any entity
                label = "O"
                for ent in entities:
                    ent_start = ent["start"]
                    ent_end = ent["end"]
                    ent_label = ent["label"]
                    
                    # Check overlap
                    if start < ent_end and end > ent_start:
                        # Token overlaps with entity
                        if start <= ent_start:
                            # Token starts at or before entity start -> B-
                            label = f"B-{ent_label}"
                        else:
                            # Token is inside entity -> I-
                            label = f"I-{ent_label}"
                        break
                
                token_labels.append(label2id.get(label, 0))
            
            all_labels.append(token_labels)
        
        tokenized["labels"] = all_labels
        # Remove offset_mapping as it's not needed for training
        del tokenized["offset_mapping"]
        
        return tokenized
    
    # Create datasets
    print("\n[3] Creating datasets...")
    train_dataset = Dataset.from_list(train_data)
    val_dataset = Dataset.from_list(val_data)
    
    # Get columns to remove (all except what tokenizer produces)
    remove_cols = train_dataset.column_names
    
    train_tokenized = train_dataset.map(
        tokenize_and_align,
        batched=True,
        batch_size=1000,
        remove_columns=remove_cols,
        desc="Tokenizing train",
    )
    val_tokenized = val_dataset.map(
        tokenize_and_align,
        batched=True,
        batch_size=1000,
        remove_columns=remove_cols,
        desc="Tokenizing val",
    )
    
    print(f"    Train tokens: {len(train_tokenized)}")
    print(f"    Val tokens: {len(val_tokenized)}")
    
    # Load model
    print("\n[4] Loading model...")
    model = AutoModelForTokenClassification.from_pretrained(
        BASE_MODEL,
        num_labels=len(bio_labels),
        id2label=id2label,
        label2id=label2id,
    )
    print(f"    Model: {BASE_MODEL}")
    print(f"    Num labels: {len(bio_labels)}")
    
    # Training args
    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_steps=100,
        fp16=True,
        report_to="none",
        dataloader_num_workers=4,
    )
    
    # Metrics
    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=2)
        
        # Flatten and filter out -100
        true_preds = []
        true_labels = []
        
        for pred_seq, label_seq in zip(predictions, labels):
            for p, l in zip(pred_seq, label_seq):
                if l != -100:
                    true_preds.append(id2label[p])
                    true_labels.append(id2label[l])
        
        # Entity-level metrics (non-O only)
        tp = fp = fn = 0
        for p, l in zip(true_preds, true_labels):
            p_is_entity = p != "O"
            l_is_entity = l != "O"
            
            if l_is_entity and p == l:
                tp += 1
            elif p_is_entity and not l_is_entity:
                fp += 1
            elif l_is_entity and p != l:
                fn += 1
                if p_is_entity:
                    fp += 1
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    
    # Data collator
    data_collator = DataCollatorForTokenClassification(tokenizer)
    
    # Trainer
    print("\n[5] Training...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tokenized,
        eval_dataset=val_tokenized,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )
    
    trainer.train()
    
    # Save final model
    print("\n[6] Saving model...")
    final_dir = OUTPUT_DIR / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    
    # Save label mapping
    with open(final_dir / "label_map.json", "w") as f:
        json.dump({"label2id": label2id, "id2label": {str(k): v for k, v in id2label.items()}}, f, indent=2)
    
    # Final evaluation
    print("\n[7] Final evaluation...")
    results = trainer.evaluate()
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Model saved to: {final_dir.absolute()}")
    print(f"F1:        {results['eval_f1']*100:.1f}%")
    print(f"Precision: {results['eval_precision']*100:.1f}%")
    print(f"Recall:    {results['eval_recall']*100:.1f}%")
    print("=" * 60)


if __name__ == "__main__":
    main()
