from __future__ import annotations
import os
import math
import torch
from typing import Any, Dict, List, Tuple

from transformers import AutoTokenizer, AutoModelForCausalLM

from api import FastRewardCalculator


def load_counts_and_reward(counts_dir: str, epsilon: float = 1e-9) -> FastRewardCalculator:
    """Load FastRewardCalculator from the counts directory (expects a trigram pickle)."""
    cache_file = os.path.join(counts_dir, "trigram_probs.pkl")
    return FastRewardCalculator(cache_file, epsilon=epsilon)


def load_model(model_name: str, hf_token: str | None, device: str = "cuda:0") -> Tuple[Any, Any, int]:
    """
    Load tokenizer and model. Try to load in 8-bit (if bitsandbytes available) using device_map='auto'.
    If hf_token is provided it is passed as use_auth_token.
    Returns (tokenizer, model, eos_id).
    """
    use_auth = hf_token if hf_token and len(hf_token) > 0 else None
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, use_auth_token=use_auth)

    # ensure pad token exists
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is not None:
            tokenizer.add_special_tokens({"pad_token": tokenizer.eos_token})
        else:
            tokenizer.add_special_tokens({"pad_token": "[PAD]"})

    # Try bitsandbytes 8-bit load if available
    kwargs = {"use_auth_token": use_auth}
    try:
        # load_in_8bit is supported only if bitsandbytes installed
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto",
            **kwargs,
        )
    except Exception:
        # Fallback: load normally to device (may OOM on large models)
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        try:
            model.to(device)
        except Exception:
            # If device placement fails, keep model where it is (cpu)
            pass

    model.eval()
    try:
        model.resize_token_embeddings(len(tokenizer))
    except Exception:
        pass

    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.pad_token_id
    return tokenizer, model, eos_id


# --------------------
# Helper functions for twist and intermediate targets
# --------------------
def _ids_to_tokens(tokenizer, ids: List[int]) -> List[str]:
    return tokenizer.convert_ids_to_tokens(ids)


def cal_intermediate_target_dist(reward_calc: FastRewardCalculator, tokenizer, full_ids: List[int]) -> float:
    """
    Compute E_{x_{t+1} ~ ptri(.|a,b)} [ r(a,b,x_{t+1}) ] where (a,b) are the last two tokens in full_ids.
    If fewer than 2 tokens are present, fallback to bigram expectation if available, else 0.0.
    Returns a non-negative float (the expected per-trigram reward).
    """
    toks = _ids_to_tokens(tokenizer, full_ids)
    L = len(toks)
    if L >= 2:
        a, b = toks[-2], toks[-1]
        bigram_key = f"{a},{b}"
        tri_map = getattr(reward_calc, "_tri_by_bigram", None)
        eps = getattr(reward_calc, "_eps", 1e-9)
        if tri_map is not None and bigram_key in tri_map:
            succ = tri_map[bigram_key]
            exp_val = 0.0
            for p in succ.values():
                if p <= 0.0:
                    p = eps
                exp_val += p * (-math.log(p))
            return float(exp_val)
        # fallback: try bigram_probs stored in cache (if present)
        bigram_map = getattr(reward_calc, "_bigram_probs", None)
        if isinstance(bigram_map, dict) and a in bigram_map:
            succ = bigram_map[a]
            exp_val = 0.0
            for p in succ.values():
                if p <= 0.0:
                    p = eps
                exp_val += p * (-math.log(p))
            return float(exp_val)
        # last fallback: scan tri_probs keys starting with "a,b," (slow) -- avoid in normal case
        tri_flat = getattr(reward_calc, "_tri_probs", {})
        prefix = f"{a},{b},"
        exp_val = 0.0
        for key, p in tri_flat.items():
            if key.startswith(prefix):
                if p <= 0.0:
                    p = eps
                exp_val += p * (-math.log(p))
        return float(exp_val)
    elif L == 1:
        # Expectation under bigram model pbi(.|xt) if available
        a = toks[-1]
        bigram_map = getattr(reward_calc, "_bigram_probs", None)
        eps = getattr(reward_calc, "_eps", 1e-9)
        if isinstance(bigram_map, dict) and a in bigram_map:
            succ = bigram_map[a]
            exp_val = 0.0
            for p in succ.values():
                if p <= 0.0:
                    p = eps
                exp_val += p * (-math.log(p))
            return float(exp_val)
        # fallback: can't compute expectation
        return 0.0
    else:
        return 0.0


def cal_twist_function(reward_calc: FastRewardCalculator, tokenizer, beta: float, seq_ids: List[int]) -> float:
    """
    Return log(phi_t) for a sequence seq_ids (full context).
    - If generated length t >= 2: log_phi = beta * E_{xt+1~ptri(.|xt-1,xt)}[ r(...) ]
    - If 1 <= t < 2: log_phi = beta * E_{xt+1~pbi(.|xt)}[ r(...) ]
    - Else (t < 1): return 0.0
    We return log(phi_t) so tsmc_for_prompt can do log-space arithmetic.
    """
    # seq_ids: full context (prompt + generated). The twist depends only on last 1 or 2 tokens.
    toks = _ids_to_tokens(tokenizer, seq_ids)
    # number of generated tokens is not required for twist def: twist uses last tokens
    L = len(toks)
    if L < 1:
        return 0.0

    expectation = cal_intermediate_target_dist(reward_calc, tokenizer, seq_ids)
    log_phi = float(beta * expectation)
    return log_phi


# --------------------
# Sampling helpers
# --------------------
def _sample_top_k_from_logits(logits: torch.Tensor, k: int, rng: torch.Generator | None = None) -> Tuple[int, float]:
    """
    Sample one token id from top-k logits and return (token_id, log_prob_of_choice_under_topk-normalized).
    """
    V = logits.size(0)
    k_use = min(max(1, k), V)
    topk_vals, topk_idx = torch.topk(logits, k_use)
    topk_logp = torch.log_softmax(topk_vals, dim=0)  # log-probs over topk
    probs = torch.exp(topk_logp)
    if rng is None:
        choice = torch.multinomial(probs, num_samples=1).item()
    else:
        choice = torch.multinomial(probs, num_samples=1, generator=rng).item()
    token_id = int(topk_idx[choice].item())
    logp = float(topk_logp[choice].item())
    return token_id, logp


def _stable_normalize_from_log(log_ws: List[float]) -> List[float]:
    max_lw = max(log_ws)
    exps = [math.exp(lw - max_lw) for lw in log_ws]
    s = sum(exps)
    if s == 0.0:
        n = len(log_ws)
        return [1.0 / n] * n
    return [e / s for e in exps]


# --------------------
# Main TSMC
# --------------------
@torch.no_grad()
def tsmc_for_prompt(
    tokenizer: Any,
    model: Any,
    reward_calc: Any,
    *,
    prefix: str,
    N: int,
    max_new_tokens: int,
    eos_id: int,
    beta: float,
    k: int,
) -> Dict:
    """
    Run TSMC for a single prompt. Follows Algorithm 3 in the assignment.
    Returns:
      {"samples": [{"text": str, "weight": float}, ...], "normalized_weights": [float, ...]}
    """
    device = next(model.parameters()).device if any(True for _ in model.parameters()) else torch.device("cpu")
    # tokenize prompt without special tokens to match trigram tokenization
    enc = tokenizer(prefix, return_tensors="pt", add_special_tokens=False)
    prompt_ids = enc["input_ids"].squeeze(0).to(device)
    prompt_len = prompt_ids.size(0)

    # initialize N particles: each particle holds current ids, log_phi_prev = log phi_{t-1}, logP_prefix = log Pllama of generated tokens (excludes prompt)
    particles = [{"ids": prompt_ids.clone(), "log_phi_prev": 0.0, "logP_prefix": 0.0} for _ in range(N)]

    # RNG for sampling
    rng = None  # use global randomness; seeded externally by task3 if desired

    for t in range(1, max_new_tokens + 1):
        candidate_ids = []
        candidate_log_phi = []
        candidate_logP = []      # log Pllama(x_t | context) for this new token
        candidate_logP_prefix = []  # cumulative log Pllama of generated tokens up to t (excluding prompt)

        # Propose next token for each particle
        for p in particles:
            ids = p["ids"]
            outputs = model(input_ids=ids.unsqueeze(0))
            logits = outputs.logits[0, -1, :].to("cpu")  # move to cpu for sampling
            token_id, logp = _sample_top_k_from_logits(logits, k=k, rng=rng)

            # build new ids (on device)
            new_ids = torch.cat([ids.cpu(), torch.tensor([token_id], dtype=ids.dtype)], dim=0).to(device)
            seq_ids_list = new_ids.cpu().tolist()

            # compute log_phi_t (twist) for this candidate
            log_phi_t = float(cal_twist_function(reward_calc, tokenizer, beta, seq_ids_list))

            candidate_ids.append(new_ids)
            candidate_log_phi.append(log_phi_t)
            candidate_logP.append(float(logp))
            # cumulative prefix logP (generated tokens only) is previous prefix + current proposal logp
            candidate_logP_prefix.append(float(p["logP_prefix"] + logp))

        # compute incremental log-weights according to Algorithm 3
        log_ws = []
        for i, p in enumerate(particles):
            log_phi_t = candidate_log_phi[i]
            log_phi_prev = p["log_phi_prev"]
            logP_current = candidate_logP[i]
            if t < max_new_tokens:
                # w_t = phi_t / phi_{t-1} / Pllama(x_t | context)
                # log_w = log_phi_t - log_phi_prev - logP_current
                log_w = log_phi_t - log_phi_prev - logP_current
            else:
                # final step: w_T = pi_T(x1:T) / phi_{T-1}(x1:T-1) / Pllama(x_T | ...)
                # where pi_T = Pllama(x1:T) * exp(beta * R(x1:T))
                # cancelling the Pllama(x_T|...) term yields: log_w = log Pllama(x1:T-1) + beta*R_seq - log_phi_prev
                seq_ids = candidate_ids[i].cpu().tolist()
                tok_strings = tokenizer.convert_ids_to_tokens(seq_ids)
                R_seq = reward_calc.calculate_reward_tokens(tok_strings, normalize=True)
                logP_prefix = p["logP_prefix"]  # log Pllama of generated tokens BEFORE adding current token
                log_w = float(logP_prefix + beta * R_seq - log_phi_prev)
            log_ws.append(float(log_w))

        # normalize weights (for resampling)
        normalized_ws = _stable_normalize_from_log(log_ws)

        if t < max_new_tokens:
            # resample N particles according to normalized_ws
            probs = torch.tensor(normalized_ws, dtype=torch.double)
            if (probs > 0).any():
                samples_idx = torch.multinomial(probs, num_samples=N, replacement=True)
            else:
                samples_idx = torch.multinomial(torch.ones(len(normalized_ws)), num_samples=N, replacement=True)

            new_particles = []
            for idx in samples_idx.tolist():
                new_particles.append({
                    "ids": candidate_ids[idx].to(device).clone(),
                    "log_phi_prev": float(candidate_log_phi[idx]),
                    "logP_prefix": float(candidate_logP_prefix[idx]),
                })
            particles = new_particles
        else:
            # final: return the candidate sequences and normalized_weights (note candidate set size == N)
            out = []
            # Use the candidate set order (one candidate per original particle)
            for seq_ids, w in zip([c.cpu().tolist() for c in candidate_ids], normalized_ws):
                text = tokenizer.decode(seq_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True)
                out.append({"text": text, "weight": float(w)})
            return {"samples": out, "normalized_weights": normalized_ws}

    # fallback empty
    return {"samples": [], "normalized_weights": []}
