#!/usr/bin/env python3
"""
Task 0: Baseline Decoding Methods with Reward-Augmented Trigram Bias
Generates Tharoor-esque sentences by rewarding rare trigrams.
"""

import torch
import json
import random
import numpy as np
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
import pickle


def set_seed(seed: int = 123):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_trigram_probs(path: str):
    """Load precomputed trigram probabilities."""
    with open(path, "rb") as f:
        trigram_probs = pickle.load(f)
    return trigram_probs  # dict of {(w1,w2,w3): p}


def trigram_reward(tokens, trigram_probs):
    """Compute cumulative trigram rarity reward for a sequence of tokens."""
    reward = 0.0
    for t in range(2, len(tokens)):
        tri = tuple(tokens[t - 2 : t + 1])
        p = trigram_probs.get(tri, 1.0)  # use 1.0 if trigram unseen
        reward += -np.log(p + 1e-12)  # log-probability as rarity
    if len(tokens) > 2:
        reward /= len(tokens)  # normalize by length
    return reward


def generate_baseline_reward(
    model,
    tokenizer,
    prompts,
    method: str,
    B: int,
    trigram_probs,
    beta: float = 1.0,
    tau: float = 1.0,
    k: int = 10,
    max_new_tokens: int = 64,
    device: str = "cuda:0",
):
    """Generate sequences with optional reward augmentation."""
    results = []
    eos_token_id = tokenizer.eos_token_id
    vocab_size = model.config.vocab_size

    for pid, prompt in enumerate(tqdm(prompts, desc=f"Generating [{method}]")):
        prompt_text = prompt if isinstance(prompt, str) else prompt.get("input", "")
        inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
        prompt_len = inputs.input_ids.size(1)

        all_continuations = []

        for b in range(B):
            generated = inputs.input_ids.clone()
            past_key_values = None

            for step in range(max_new_tokens):
                with torch.no_grad():
                    outputs = model(input_ids=generated, use_cache=True)
                    logits = outputs.logits[:, -1, :]  # last token logits

                # Reward adjustment (only if step >= 2 to have trigram)
                if step >= 2:
                    last_two = generated[0, -2:].tolist()
                    logit_adjust = torch.zeros_like(logits)
                    for token_id in range(vocab_size):
                        tri = tuple(last_two + [token_id])
                        r = -np.log(trigram_probs.get(tri, 1e-12))  # rarity reward
                        logit_adjust[0, token_id] += beta * r
                    logits = logits + logit_adjust.to(device)

                # Apply decoding strategy
                if method == "greedy":
                    next_token = torch.argmax(logits, dim=-1)
                else:
                    # Temperature scaling
                    logits = logits / tau
                    if method == "topk":
                        topk_logits, topk_idx = torch.topk(logits, k)
                        probs = torch.softmax(topk_logits, dim=-1)
                        next_token = topk_idx[0, torch.multinomial(probs, 1)]
                    else:  # temperature sampling
                        probs = torch.softmax(logits, dim=-1)
                        next_token = torch.multinomial(probs, 1)

                generated = torch.cat([generated, next_token.unsqueeze(0)], dim=1)

                if next_token.item() == eos_token_id:
                    break

            # Decode continuation (exclude prompt)
            decoded = tokenizer.decode(generated[0, prompt_len:], skip_special_tokens=True)
            all_continuations.append({"text": decoded, "weight": 1.0})

        # Compute metrics
        # Expected reward
        rewards = []
        for cont in all_continuations:
            tokens = tokenizer.encode(cont["text"])
            r = trigram_reward(tokens, trigram_probs)
            rewards.append(r)
        expected_reward = float(np.mean(rewards))

        # Mean NLL & Perplexity
        nlls = []
        for cont in all_continuations:
            tokens = tokenizer.encode(cont["text"])
            if len(tokens) < 1:
                continue
            input_ids = torch.tensor(tokens).unsqueeze(0).to(device)
            with torch.no_grad():
                outputs = model(input_ids=input_ids)
                logits = outputs.logits
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 1:].contiguous()
            log_probs = torch.nn.functional.log_softmax(shift_logits, dim=-1)
            nll = -log_probs.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1).sum().item()
            nlls.append(nll)
        mean_nll = float(np.mean(nlls))
        perplexity = float(np.exp(mean_nll / max(1, np.mean([len(tokenizer.encode(c['text'])) for c in all_continuations]))))

        # Entropy
        all_tokens = [tokenizer.encode(c["text"]) for c in all_continuations]
        flat_tokens = [t for seq in all_tokens for t in seq]
        if len(flat_tokens) > 0:
            counts = np.bincount(flat_tokens, minlength=vocab_size)
            probs = counts / counts.sum()
            entropy = -np.sum([p * np.log(p + 1e-12) for p in probs if p > 0])
        else:
            entropy = 0.0

        results.append(
            {
                "prompt_id": pid + 1,
                "prefix": prompt_text,
                "continuations": [
                    {
                        "method": method.capitalize(),
                        "samples": all_continuations,
                        "normalized_weights": [1.0] * len(all_continuations),
                    }
                ],
                "expected_reward": expected_reward,
                "mean_nll": mean_nll,
                "perplexity": perplexity,
                "entropy": entropy,
                "num_samples": B,
            }
        )

    return results


def run_baseline(
    hf_token,
    method,
    test_prompts,
    A,
    B,
    trigram_probs,
    tau=1.0,
    k=10,
    beta=1.0,
    out_file="outputs.jsonl",
    device="cuda:0",
    seed=123,
):
    set_seed(seed)

    # Load model & tokenizer
    model_name = "meta-llama/Meta-Llama-3-8B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_auth_token=hf_token)
    model = AutoModelForCausalLM.from_pretrained(model_name, use_auth_token=hf_token)
    model.to(device)
    model.eval()

    prompts = test_prompts[:A]

    results = generate_baseline_reward(
        model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        method=method,
        B=B,
        trigram_probs=trigram_probs,
        beta=beta,
        tau=tau,
        k=k,
        device=device,
    )

    with open(out_file, "w", encoding="utf-8") as f:
        for r in results:
            json.dump(r, f)
            f.write("\n")

    print(f"[✓] {method.capitalize()} decoding with reward completed.")
    print(f"[→] Output saved to: {out_file}")
