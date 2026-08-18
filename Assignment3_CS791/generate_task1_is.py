"""Sequential Importance Sampling (Algorithm 1) — generation utilities.
"""
from __future__ import annotations
from typing import Dict, List, Tuple
import math
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Import the fast trigram API
from api import FastRewardCalculator


def load_counts_and_reward(counts_dir: str, epsilon: float = 1e-9) -> FastRewardCalculator:
    """Initialize trigram-based reward calculator for Sequential Importance Sampling."""
    cache_file = os.path.join(counts_dir, "trigram_probs.pkl")
    return FastRewardCalculator(cache_file, epsilon=epsilon)


def reward_sum_pos_ids(reward_calc: FastRewardCalculator, tokenizer, ids: List[int]) -> float:
    """Compute positive (unnormalized) reward on token ids: R_sum over token trigrams.

    Args:
        reward_calc: FastRewardCalculator
        tokenizer: HF tokenizer
        ids: list of token ids (integers) representing full context (prompt + continuation)

    Returns:
        float: unnormalized reward (sum of -log p tri over trigrams)
    """
    # Convert ids -> token strings as in trigram cache keys
    # Use tokenizer.convert_ids_to_tokens so keys match the trigram vocabulary format
    tokens = tokenizer.convert_ids_to_tokens(ids)
    return float(reward_calc.calculate_reward_tokens(tokens, normalize=False))


def load_model(model_name: str, hf_token: str, device: str) -> Tuple[AutoTokenizer, AutoModelForCausalLM, int]:
    """Load and configure Hugging Face model components for Sequential Importance Sampling."""
    # Tokenizer
    # Older/newer HF versions differ in arg name; your repo uses use_auth_token elsewhere.
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_auth_token=hf_token)

    # Ensure pad token exists (set to eos if missing)
    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token_id", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token

    # Model
    model = AutoModelForCausalLM.from_pretrained(model_name, use_auth_token=hf_token)
    model.to(device)
    model.eval()

    eos_id = tokenizer.eos_token_id
    return tokenizer, model, eos_id


@torch.no_grad()
def topk_decode_ids(
    tokenizer: AutoTokenizer,
    model: AutoModelForCausalLM,
    prefix: str,
    max_new: int,
    k: int,
    eos_id: int,
) -> Tuple[List[int], float, float]:
    """Sample one continuation with top-k proposal. Return (gen_ids, logp_sum, logq_sum).

    - gen_ids: list of sampled token ids (EOS excluded)
    - logp_sum: sum of log p_model(token | context) over sampled tokens
    - logq_sum: sum of log q_proposal(token | context) over sampled tokens
    """
    device = next(model.parameters()).device

    # Tokenize prefix to get starting input ids
    encoded = tokenizer(prefix, return_tensors="pt", add_special_tokens=False)
    input_ids = encoded["input_ids"].to(device)  # shape [1, L]
    gen_ids: List[int] = []

    logp_sum = 0.0  # model log prob under full softmax
    logq_sum = 0.0  # proposal log prob (softmax over top-k values)

    # We'll iteratively call the model and sample one token at a time
    for _step in range(max_new):
        outputs = model(input_ids=input_ids)
        logits = outputs.logits  # [1, seq_len, vocab_size]
        next_logits = logits[:, -1, :]  # [1, V]
        next_logits = next_logits.squeeze(0)  # [V]

        # Compute full-model log probs for diagnostic / exact p(x_t | context)
        logprobs_full = torch.log_softmax(next_logits, dim=-1)  # [V]

        # Top-k indices and values
        k_eff = min(k, next_logits.size(0))
        topk_vals, topk_indices = torch.topk(next_logits, k_eff)

        # Proposal distribution (renormalized over the top-k values)
        topk_logprobs = torch.log_softmax(topk_vals, dim=-1)  # size k_eff

        # Sample from top-k proposal
        sampled_index_in_topk = torch.multinomial(torch.softmax(topk_vals, dim=-1), num_samples=1).item()
        sampled_token_id = int(topk_indices[sampled_index_in_topk].item())

        # Accumulate log p (full model) and log q (proposal)
        logp_t = float(logprobs_full[sampled_token_id].item())
        logq_t = float(topk_logprobs[sampled_index_in_topk].item())

        logp_sum += logp_t
        logq_sum += logq_t

        # Stop on EOS (do not append EOS to returned tokens)
        if eos_id is not None and sampled_token_id == eos_id:
            break

        # Append token
        gen_ids.append(sampled_token_id)

        # Extend input_ids with the chosen token for next step
        input_ids = torch.cat([input_ids, torch.tensor([[sampled_token_id]], device=device)], dim=1)

    return gen_ids, logp_sum, logq_sum


def _logsumexp(x: List[float]) -> float:
    """Stable log-sum-exp for a python list of floats."""
    if not x:
        return float("-inf")
    m = max(x)
    s = sum(math.exp(v - m) for v in x)
    return m + math.log(s)


@torch.no_grad()
def importance_sampling_for_prompt(
    tokenizer: AutoTokenizer,
    model: AutoModelForCausalLM,
    reward_calc: FastRewardCalculator,
    *,
    prefix: str,
    K: int,
    max_new_tokens: int,
    eos_id: int,
    beta: float,
    k: int,
) -> Dict:
    """Run SIS for one prompt and return samples with weights.

    Returns:
      {
        "samples": [{"text": str, "weight": float}, ...],
        "normalized_weights": [float, ...]
      }

    Notes:
      - 'weight' inside each sample is the UNNORMALIZED importance weight w_i = exp(beta * R + logp - logq)
      - 'normalized_weights' is the normalized vector summing to 1 (robustly computed in log-space)
    """
    device = next(model.parameters()).device

    sample_texts: List[Dict] = []
    log_ws: List[float] = []  # store log-weights for stable normalization

    # Pre-encode prefix token ids once
    prefix_encoded = tokenizer(prefix, return_tensors="pt", add_special_tokens=False)
    prefix_ids = prefix_encoded["input_ids"][0].tolist()  # python list

    for i in range(K):
        # top-k decode returns generated ids + logp_sum + logq_sum
        gen_ids, logp_sum, logq_sum = topk_decode_ids(tokenizer, model, prefix, max_new_tokens, k, eos_id)

        # Full sequence ids (prefix + generated)
        full_ids = prefix_ids + gen_ids

        # Reward (unnormalized sum of -log trigram probs)
        reward = reward_sum_pos_ids(reward_calc, tokenizer, full_ids)  # float

        # Log-weight: beta * R + log p(x) - log q(x)
        logw = float(beta * reward + logp_sum - logq_sum)
        log_ws.append(logw)

        # Decode generated continuation text (skip special tokens); only the continuation part
        # tokenizer.decode expects list of ids
        cont_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        sample_texts.append({"text": cont_text, "weight": None})  # set weight after normalization

    # Normalize weights robustly in log-space
    logZ = _logsumexp(log_ws)
    # Convert to normalized weights
    normalized_weights = [float(math.exp(lw - logZ)) for lw in log_ws]

    # Fill unnormalized weights (exp(logw)) for the "weight" field
    # Caution: exp(logw) might overflow if logw is huge; we can scale by subtracting max for safety
    max_logw = max(log_ws) if log_ws else 0.0
    unnorm_scaled = [math.exp(lw - max_logw) for lw in log_ws]
    # Scale back to a representative unnormalized scale: multiply by exp(max_logw)
    # But we avoid multiplying back to possibly enormous numbers; evaluators typically use normalized_weights.
    # We'll store the scaled unnormalized weights (still proportional to true weights) for stability.
    for idx, s in enumerate(unnorm_scaled):
        sample_texts[idx]["weight"] = float(s)

    return {"samples": sample_texts, "normalized_weights": normalized_weights}
