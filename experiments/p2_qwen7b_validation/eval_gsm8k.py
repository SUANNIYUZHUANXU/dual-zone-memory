"""
GSM8K evaluation scaffold (offline, local JSONL).

Purpose:
    Evaluate a Qwen2.5-7B model (or any compatible causal LM) on a local
    GSM8K JSONL subset. This script performs standard inference and
    accuracy computation only.

Scope:
    - Public evaluation scaffolding.
    - Does NOT contain the gradient-free local weight-writing implementation,
      direction construction, autocalibration, closed-loop correction,
      multi-path merge, triple-lock thresholds, or raw experiment logs.
    - Can be used to evaluate a clean baseline model or a model after
      external controlled experiments.

Expected input:
    Local GSM8K JSONL file with each line containing:
        {"question": "...", "answer": "... #### 123"}

Environment variables / CLI:
    MODEL_PATH       Path to the model directory (required)
    GSM8K_PATH       Path to local GSM8K JSONL file (required)
    NUM_SAMPLES      Number of questions to evaluate (default: 100)
    MAX_NEW_TOKENS   Max generation length (default: 512)
"""

import argparse
import json
import os
import re
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def extract_prediction(text: str) -> str:
    """Extract final numeric answer from model output."""
    match = re.search(r"####\s*(-?\d+)", text)
    if match:
        return match.group(1)
    numbers = re.findall(r"-?\d+", text)
    return numbers[-1] if numbers else ""


def extract_ground_truth(answer: str) -> str:
    """Extract final numeric answer from GSM8K reference answer."""
    return answer.split("####")[-1].strip().replace(",", "")


def load_gsm8k(path: str, num_samples: int):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data[:num_samples]


def evaluate_gsm8k(model, tokenizer, dataset, max_new_tokens=512, verbose=True):
    correct = 0
    total = len(dataset)
    errors = []

    for idx, item in enumerate(dataset):
        question = item["question"]
        ground_truth = extract_ground_truth(item["answer"])

        messages = [{"role": "user", "content": question}]
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.0,
                no_repeat_ngram_size=0,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        generated = tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:],
            skip_special_tokens=True,
        )
        predicted = extract_prediction(generated)

        ok = predicted == ground_truth
        if ok:
            correct += 1
        else:
            errors.append((idx, predicted, ground_truth))

        if verbose and idx < 5:
            print(f"\n--- Question {idx + 1} ---")
            print(f"Question: {question[:150]}")
            print(f"Ground truth: {ground_truth}")
            print(f"Model output (first 400 chars): {generated[:400]}")
            print(f"Extracted prediction: {predicted}")
            print(f"Result: {'PASS' if ok else 'FAIL'}")

        if verbose:
            pct = (idx + 1) / total * 100
            cur_acc = correct / (idx + 1) * 100
            sys.stdout.write(
                f"\rProgress: {idx + 1}/{total} ({pct:.0f}%)  "
                f"Correct: {correct}  Accuracy: {cur_acc:.1f}%   "
            )
            sys.stdout.flush()

    if verbose:
        print()

    accuracy = correct / total if total else 0.0
    print("\n" + "=" * 60)
    print("GSM8K Evaluation Result")
    print("=" * 60)
    print(f"Correct: {correct} / {total}")
    print(f"Accuracy: {accuracy:.2%}")
    print("=" * 60)

    if verbose and errors:
        print("First 5 errors:")
        for idx, pred, gt in errors[:5]:
            print(f"  Q{idx}: predicted='{pred}' ground_truth='{gt}'")

    return correct, total, accuracy


def main():
    parser = argparse.ArgumentParser(description="Offline GSM8K evaluation scaffold.")
    parser.add_argument(
        "--model-path",
        default=os.environ.get("MODEL_PATH", ""),
        help="Path to local model directory (or set MODEL_PATH env var).",
    )
    parser.add_argument(
        "--data-path",
        default=os.environ.get("GSM8K_PATH", ""),
        help="Path to local GSM8K JSONL file (or set GSM8K_PATH env var).",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=int(os.environ.get("NUM_SAMPLES", "100")),
        help="Number of questions to evaluate.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=int(os.environ.get("MAX_NEW_TOKENS", "512")),
        help="Max generation tokens.",
    )
    args = parser.parse_args()

    if not args.model_path:
        raise ValueError("MODEL_PATH is required. Pass --model-path or set env MODEL_PATH.")
    if not args.data_path:
        raise ValueError("GSM8K_PATH is required. Pass --data-path or set env GSM8K_PATH.")

    print("Loading model:", args.model_path)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        device_map="cuda:0",
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token

    print("Loading dataset:", args.data_path)
    dataset = load_gsm8k(args.data_path, args.num_samples)
    print(f"Loaded {len(dataset)} questions.")

    evaluate_gsm8k(
        model,
        tokenizer,
        dataset,
        max_new_tokens=args.max_new_tokens,
        verbose=True,
    )


if __name__ == "__main__":
    main()
