#!/usr/bin/env python3
import pickle
import math
from typing import Dict, List, Optional


class FastRewardCalculator:
    def __init__(self, cache_file: str, epsilon: float = 1e-9):
        """
        Loads trigram probability cache.

        Accepted pickle formats:
          - flat dict: { "tok1,tok2,tok3": prob, ... }
          - wrapped dict: { "trigram_probs": {...}, "bigram_probs": {...} }

        After load this object exposes:
          - self._tri_probs : flat dict keyed by "tok1,tok2,tok3" -> prob
          - self._bigram_probs : optional dict keyed by "tok1,tok2" -> {tok3: prob} OR a (token->succ) map
          - self._tri_by_bigram : dict keyed by "tok1,tok2" -> {tok3: prob} (built for fast lookup)
          - self._eps : float smoothing floor for unseen trigrams
          - self.token_lm.logp(t1,t2,t3) -> log ptri(t3 | t1,t2)
        """
        with open(cache_file, "rb") as f:
            cache = pickle.load(f)

        # Accept either wrapped or flat formats
        if isinstance(cache, dict) and "trigram_probs" in cache:
            tri_raw = cache["trigram_probs"]
            bigram_raw = cache.get("bigram_probs", None)
        else:
            # assume the file itself is the trigram dict
            tri_raw = cache
            bigram_raw = None

        # tri_raw is expected to be { "tok1,tok2,tok3": prob, ... }
        self._tri_probs: Dict[str, float] = {}
        for k, v in tri_raw.items():
            try:
                self._tri_probs[str(k)] = float(v)
            except Exception:
                # skip malformed entries
                continue

        # bigram_probs might be present (optional)
        self._bigram_probs = {}
        if isinstance(bigram_raw, dict):
            # could be keyed by token-ids or token-strings; assume it's already usable
            self._bigram_probs = bigram_raw

        self._eps = float(epsilon)

        # Build fast index: bigram -> {t3: prob}
        self._tri_by_bigram = {}
        for key, prob in self._tri_probs.items():
            # key format: "tok1,tok2,tok3"
            parts = key.split(",", 2)
            if len(parts) != 3:
                continue
            bigram = f"{parts[0]},{parts[1]}"
            succ = self._tri_by_bigram.get(bigram)
            if succ is None:
                succ = {}
                self._tri_by_bigram[bigram] = succ
            succ[parts[2]] = float(prob)

        # Create the minimal token LM wrapper expected by SMC/TSMC code:
        self.token_lm = _TokenLM(self._tri_probs, self._eps)

    def calculate_reward_tokens(self, tokens: List[str], normalize: bool = True) -> float:
        """
        Compute reward R on a token sequence (token strings).
        r(trigram) = -log ptri(t3 | t1,t2). We return either average (normalize=True)
        or sum (normalize=False). Returns 0.0 if fewer than 3 tokens are present.
        """
        if len(tokens) < 3:
            return 0.0

        total = 0.0
        count = 0
        for i in range(2, len(tokens)):
            t1, t2, t3 = tokens[i - 2], tokens[i - 1], tokens[i]
            key = f"{t1},{t2},{t3}"
            p = self._tri_probs.get(key, 0.0)
            if p <= 0.0:
                p = self._eps
            total += -math.log(p)
            count += 1

        if count == 0:
            return 0.0
        return (total / count) if normalize else total


class _TokenLM:
    """Minimal token-trigram LM with logp only. Internal use."""
    def __init__(self, tri_probs: Dict[str, float], eps: float):
        self._tri = tri_probs
        self._eps = eps

    @staticmethod
    def _key(t1: str, t2: str, t3: str) -> str:
        return f"{t1},{t2},{t3}"

    def logp(self, t1: str, t2: str, t3: str) -> float:
        """Return log P(t3 | t1,t2) with epsilon floor."""
        p = self._tri.get(self._key(t1, t2, t3), 0.0)
        if p <= 0.0:
            p = self._eps
        return math.log(p)
