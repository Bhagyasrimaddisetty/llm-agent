"""
Fine-tune a small Hugging Face model (DistilGPT-2) on a custom Q&A dataset.
Run: python src/finetune.py
"""

import json
import os
from datasets import Dataset
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    TrainingArguments, Trainer, DataCollatorForLanguageModeling
)
import torch

# ── Custom dataset ─────────────────────────────────────────────
QA_DATA = [
    {"text": "Q: What is machine learning? A: Machine learning is a subset of AI that enables systems to learn from data without being explicitly programmed."},
    {"text": "Q: What is deep learning? A: Deep learning uses neural networks with multiple layers to learn complex patterns from large amounts of data."},
    {"text": "Q: What is a neural network? A: A neural network is a computational model inspired by the human brain, consisting of layers of interconnected nodes."},
    {"text": "Q: What is NLP? A: Natural Language Processing is a branch of AI that enables computers to understand, interpret, and generate human language."},
    {"text": "Q: What is a transformer model? A: A transformer is a neural network architecture that uses self-attention mechanisms to process sequential data in parallel."},
    {"text": "Q: What is overfitting? A: Overfitting occurs when a model learns training data too well, including noise, causing poor performance on unseen data."},
    {"text": "Q: What is a loss function? A: A loss function measures how far a model's predictions are from the actual values during training."},
    {"text": "Q: What is backpropagation? A: Backpropagation is an algorithm that calculates gradients of the loss function to update model weights during training."},
    {"text": "Q: What is a hyperparameter? A: A hyperparameter is a configuration variable set before training, such as learning rate, batch size, or number of layers."},
    {"text": "Q: What is transfer learning? A: Transfer learning reuses a model trained on one task as the starting point for a different but related task."},
    {"text": "Q: What is RAG? A: Retrieval-Augmented Generation combines information retrieval with text generation to produce more accurate and grounded responses."},
    {"text": "Q: What is a vector store? A: A vector store is a database that stores numerical vector representations of data for fast similarity search."},
    {"text": "Q: What is prompt engineering? A: Prompt engineering is the practice of designing and optimising inputs to language models to produce desired outputs."},
    {"text": "Q: What is an embedding? A: An embedding is a dense numerical representation of data such as text or images in a continuous vector space."},
    {"text": "Q: What is FAISS? A: FAISS is Facebook AI Similarity Search, a library for efficient similarity search and clustering of dense vectors."},
    {"text": "Q: What is LangChain? A: LangChain is a framework for building applications powered by language models, with tools for chaining prompts and integrating data sources."},
    {"text": "Q: What is fine-tuning? A: Fine-tuning adapts a pre-trained model to a specific task by continuing training on a smaller, task-specific dataset."},
    {"text": "Q: What is tokenisation? A: Tokenisation splits text into smaller units called tokens, which are the basic units processed by language models."},
    {"text": "Q: What is attention mechanism? A: The attention mechanism allows a model to focus on relevant parts of the input when generating each output token."},
    {"text": "Q: What is a language model? A: A language model is an AI system trained to predict and generate human language by learning statistical patterns from text."},
]

def tokenize(examples, tokenizer, max_length=128):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=max_length,
        padding="max_length"
    )

def main():
    print("=" * 60)
    print("  LLM Fine-Tuning on Custom AI/ML Q&A Dataset")
    print("=" * 60)

    model_name = "distilgpt2"
    print(f"\n[1/5] Loading tokenizer and model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name)
    print(f"      Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    print(f"\n[2/5] Preparing dataset ({len(QA_DATA)} samples)")
    dataset = Dataset.from_list(QA_DATA)
    split = dataset.train_test_split(test_size=0.2, seed=42)
    train_ds = split["train"].map(lambda x: tokenize(x, tokenizer), batched=True)
    eval_ds  = split["test"].map(lambda x: tokenize(x, tokenizer), batched=True)
    train_ds.set_format("torch", columns=["input_ids", "attention_mask"])
    eval_ds.set_format("torch",  columns=["input_ids", "attention_mask"])
    print(f"      Train: {len(train_ds)} samples | Eval: {len(eval_ds)} samples")

    print("\n[3/5] Configuring training arguments")
    os.makedirs("outputs/finetuned-model", exist_ok=True)
    os.makedirs("outputs/logs", exist_ok=True)
    args = TrainingArguments(
        output_dir="outputs/finetuned-model",
        num_train_epochs=3,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        warmup_steps=10,
        weight_decay=0.01,
        learning_rate=5e-5,
        logging_dir="outputs/logs",
        logging_steps=5,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        report_to="none",
        no_cuda=not torch.cuda.is_available(),
    )

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collator,
    )

    print("\n[4/5] Starting fine-tuning...")
    train_result = trainer.train()
    metrics = train_result.metrics
    print(f"\n      Training loss : {metrics.get('train_loss', 'N/A'):.4f}")
    print(f"      Training steps: {metrics.get('train_steps_per_second', 'N/A')}")

    eval_metrics = trainer.evaluate()
    print(f"      Eval loss     : {eval_metrics.get('eval_loss', 'N/A'):.4f}")

    print("\n[5/5] Saving fine-tuned model")
    model.save_pretrained("outputs/finetuned-model/final")
    tokenizer.save_pretrained("outputs/finetuned-model/final")

    results = {
        "model": model_name,
        "dataset_size": len(QA_DATA),
        "train_samples": len(train_ds),
        "eval_samples": len(eval_ds),
        "epochs": 3,
        "train_loss": round(metrics.get("train_loss", 0), 4),
        "eval_loss": round(eval_metrics.get("eval_loss", 0), 4),
    }
    with open("outputs/training_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 60)
    print("  Fine-tuning complete!")
    print(f"  Model saved to: outputs/finetuned-model/final")
    print(f"  Results saved to: outputs/training_results.json")
    print("=" * 60)

if __name__ == "__main__":
    main()
