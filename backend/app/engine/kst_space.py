from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

from app.calculus.models import CalculusOntology


def binary_entropy(p: float) -> float:
    """Binary Shannon entropy H(p) = -(p log2 p + (1-p) log2 (1-p)) in [0, 1]."""
    p = max(0.0, min(1.0, float(p)))
    if p <= 1e-12 or p >= 1.0 - 1e-12:
        return 0.0
    return round(-(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p)), 6)


def _enumerate_order_ideals(
    kc_ids: list[str],
    parents_map: dict[str, list[str]],
    max_states: int = 4096,
) -> list[int] | None:
    """Enumerate all legal knowledge states (order ideals / down-sets) of a DAG.

    A state K (represented as a bitmask over kc_ids) is legal iff for every q in K,
    all hard prerequisites of q that lie inside kc_ids are also in K.
    Returns None if state count exceeds max_states.
    """
    n = len(kc_ids)
    idx = {kid: i for i, kid in enumerate(kc_ids)}
    parent_masks = [0] * n
    for i, kid in enumerate(kc_ids):
        mask = 0
        for p in parents_map.get(kid, []):
            if p in idx:
                mask |= 1 << idx[p]
        parent_masks[i] = mask

    # Topological ordering (Kahn)
    order: list[int] = []
    remaining = set(range(n))
    while remaining:
        rem_mask = sum(1 << j for j in remaining)
        ready = sorted(i for i in remaining if (parent_masks[i] & rem_mask) == 0)
        if not ready:
            # Cycle fallback: break deterministically
            ready = [min(remaining)]
        order.extend(ready)
        remaining.difference_update(ready)

    states: list[int] = [0]
    for i in order:
        req = parent_masks[i]
        bit = 1 << i
        additions = [s | bit for s in states if (s & req) == req]
        states.extend(additions)
        if len(states) > max_states:
            return None
    return states


@dataclass(frozen=True)
class SubspaceBlock:
    """Exact KST knowledge space over a cohesive block of KCs."""

    block_id: str
    kc_ids: tuple[str, ...]
    kc_to_bit: dict[str, int]
    states: tuple[int, ...]  # bitmasks of legal states
    state_keys: tuple[str, ...]  # canonical string keys e.g. "0", "1", ... or "b0:5"

    def state_contains(self, state_mask: int, kc_id: str) -> bool:
        bit = self.kc_to_bit.get(kc_id)
        return bit is not None and bool(state_mask & (1 << bit))

    def state_contains_all(self, state_mask: int, required_kcs: Iterable[str]) -> bool:
        req_mask = 0
        for kid in required_kcs:
            bit = self.kc_to_bit.get(kid)
            if bit is not None:
                req_mask |= 1 << bit
        return (state_mask & req_mask) == req_mask

    def uniform_prior(self) -> dict[str, float]:
        n = len(self.states)
        p = 1.0 / max(1, n)
        return {k: p for k in self.state_keys}

    def state_members(self, state_mask: int) -> list[str]:
        return [kid for i, kid in enumerate(self.kc_ids) if state_mask & (1 << i)]


class KSTKnowledgeSpace:
    """Knowledge Space Theory (Doignon & Falmagne, 1985/1999) probabilistic engine.

    - For focused units (<= 16 KCs or <= 4096 legal states), constructs a single exact
      knowledge space K with zero approximation.
    - For large multi-chapter courses (e.g. 70-KC full calculus), automatically factorizes
      by module into exact per-module KST subspaces so the exact same API runs in milliseconds
      without combinatorial explosion.
    """

    def __init__(self, ontology: CalculusOntology, max_single_states: int = 4096) -> None:
        self.ontology = ontology
        self.parents_map = ontology.parents_map(hard_only=True)
        self.children_map = ontology.children_map(hard_only=True)
        self.all_kc_ids: tuple[str, ...] = tuple(k.id for k in ontology.kcs)
        self.blocks: list[SubspaceBlock] = []
        self.kc_to_block: dict[str, SubspaceBlock] = {}
        self.is_factorized: bool = False

        # Try exact single global space first
        global_states = _enumerate_order_ideals(
            list(self.all_kc_ids), self.parents_map, max_states=max_single_states
        )
        if global_states is not None:
            blk = self._make_block("global", list(self.all_kc_ids), global_states, prefix="")
            self.blocks = [blk]
            for kid in blk.kc_ids:
                self.kc_to_block[kid] = blk
            self.is_factorized = False
        else:
            # Automatically factorize by module (each module in 70-KC calculus has 5..32 states)
            self.is_factorized = True
            mod_order: list[str] = []
            mod_kcs: dict[str, list[str]] = {}
            for kc in ontology.kcs:
                if kc.module not in mod_kcs:
                    mod_order.append(kc.module)
                    mod_kcs[kc.module] = []
                mod_kcs[kc.module].append(kc.id)

            for idx, mod in enumerate(mod_order):
                kids = mod_kcs[mod]
                st = _enumerate_order_ideals(kids, self.parents_map, max_states=max_single_states)
                if st is None:
                    # Extreme fallback: split module in half if ever > max_single_states
                    mid = len(kids) // 2
                    for sub_i, sub_kids in enumerate((kids[:mid], kids[mid:])):
                        sub_st = _enumerate_order_ideals(sub_kids, self.parents_map, max_states=max_single_states) or [0]
                        bid = f"m{idx}_{sub_i}"
                        blk = self._make_block(bid, sub_kids, sub_st, prefix=f"{bid}:")
                        self.blocks.append(blk)
                        for kid in blk.kc_ids:
                            self.kc_to_block[kid] = blk
                else:
                    bid = f"m{idx}"
                    blk = self._make_block(bid, kids, st, prefix=f"{bid}:")
                    self.blocks.append(blk)
                    for kid in blk.kc_ids:
                        self.kc_to_block[kid] = blk

    @staticmethod
    def _make_block(block_id: str, kc_ids: list[str], states: list[int], prefix: str) -> SubspaceBlock:
        kc_to_bit = {kid: i for i, kid in enumerate(kc_ids)}
        state_keys = tuple(f"{prefix}{mask}" for mask in states)
        return SubspaceBlock(
            block_id=block_id,
            kc_ids=tuple(kc_ids),
            kc_to_bit=kc_to_bit,
            states=tuple(states),
            state_keys=state_keys,
        )

    @property
    def num_states(self) -> int:
        return sum(len(b.states) for b in self.blocks)

    def uniform_prior(self) -> dict[str, float]:
        dist: dict[str, float] = {}
        for blk in self.blocks:
            dist.update(blk.uniform_prior())
        return dist

    def normalize(self, dist: dict[str, float]) -> dict[str, float]:
        out: dict[str, float] = {}
        for blk in self.blocks:
            total = sum(max(0.0, float(dist.get(k, 0.0))) for k in blk.state_keys)
            if total <= 1e-15:
                out.update(blk.uniform_prior())
            else:
                for k in blk.state_keys:
                    out[k] = max(0.0, float(dist.get(k, 0.0))) / total
        return out

    def ensure_valid_distribution(self, dist: dict[str, float] | None) -> dict[str, float]:
        if not dist:
            return self.uniform_prior()
        expected_keys = {k for blk in self.blocks for k in blk.state_keys}
        if not expected_keys.issubset(dist.keys()):
            return self.uniform_prior()
        return self.normalize(dist)

    def marginal_mastery(self, dist: dict[str, float]) -> dict[str, float]:
        """m_q = sum_{K in K, q in K} p(K)."""
        norm = self.ensure_valid_distribution(dist)
        out: dict[str, float] = {}
        for blk in self.blocks:
            for kid, bit in blk.kc_to_bit.items():
                bit_mask = 1 << bit
                m_q = sum(norm[k] for k, mask in zip(blk.state_keys, blk.states) if mask & bit_mask)
                out[kid] = round(max(0.0, min(1.0, m_q)), 6)
        return out

    def marginal_uncertainty(self, mastery: dict[str, float]) -> dict[str, float]:
        """u_q = H(m_q) in [0, 1], zero magic numbers."""
        return {kid: binary_entropy(m_q) for kid, m_q in mastery.items()}

    def joint_mastery(self, dist: dict[str, float], required_kcs: Sequence[str]) -> float:
        """Conjunctive (DINA) joint mastery m_Q = P(Q subseteq K) directly from p(K).

        In single-space mode: exact sum_{K: Q subseteq K} p(K).
        In factorized mode: product across independent module blocks, exact within each block.
        """
        valid_req = [k for k in dict.fromkeys(required_kcs) if k in self.kc_to_block]
        if not valid_req:
            return 0.5
        norm = self.ensure_valid_distribution(dist)
        by_block: dict[str, list[str]] = {}
        for kid in valid_req:
            blk = self.kc_to_block[kid]
            by_block.setdefault(blk.block_id, []).append(kid)

        joint_prob = 1.0
        for blk in self.blocks:
            req_in_blk = by_block.get(blk.block_id)
            if not req_in_blk:
                continue
            p_blk = sum(
                norm[k]
                for k, mask in zip(blk.state_keys, blk.states)
                if blk.state_contains_all(mask, req_in_blk)
            )
            joint_prob *= max(0.0, min(1.0, p_blk))
        return round(max(0.0, min(1.0, joint_prob)), 6)

    def blim_update(
        self,
        dist: dict[str, float],
        *,
        kc_id: str,
        is_correct: bool,
        beta: float,
        eta: float,
    ) -> dict[str, float]:
        """Exact BLIM multiplicative Bayesian update for a single KC observation.

        - If is_correct:
            L(correct | q in K)     = 1 - beta
            L(correct | q not in K) = eta
        - If not is_correct:
            L(wrong | q in K)       = beta
            L(wrong | q not in K)   = 1 - eta
        """
        norm = self.ensure_valid_distribution(dist)
        blk = self.kc_to_block.get(kc_id)
        if blk is None:
            return norm

        beta_c = max(1e-4, min(1.0 - 1e-4, float(beta)))
        eta_c = max(1e-4, min(1.0 - 1e-4, float(eta)))
        like_in = (1.0 - beta_c) if is_correct else beta_c
        like_out = eta_c if is_correct else (1.0 - eta_c)

        bit_mask = 1 << blk.kc_to_bit[kc_id]
        updated = dict(norm)
        total = 0.0
        for k, mask in zip(blk.state_keys, blk.states):
            mult = like_in if (mask & bit_mask) else like_out
            val = norm[k] * mult
            updated[k] = val
            total += val

        if total <= 1e-15:
            return norm
        for k in blk.state_keys:
            updated[k] /= total
        return updated

    def outer_fringe(
        self,
        mastery: dict[str, float],
        *,
        mastered_threshold: float = 0.72,
        exclude_kcs: Iterable[str] = (),
    ) -> list[str]:
        """KST Outer Fringe: KCs not yet mastered whose hard prerequisites are all mastered."""
        excluded = set(exclude_kcs)
        fringe: list[str] = []
        for kid in self.all_kc_ids:
            if kid in excluded:
                continue
            if mastery.get(kid, 0.5) >= mastered_threshold:
                continue
            prereqs = self.parents_map.get(kid, [])
            if all(mastery.get(p, 0.5) >= mastered_threshold for p in prereqs):
                fringe.append(kid)
        # Prefer nodes with highest entropy (most informative next step)
        fringe.sort(key=lambda k: binary_entropy(mastery.get(k, 0.5)), reverse=True)
        return fringe

    def half_split_target(
        self,
        mastery: dict[str, float],
        *,
        exclude_kcs: Iterable[str] = (),
        min_entropy: float = 0.35,
    ) -> str | None:
        """KST Half-Split: pick KC with maximum binary entropy u_q (closest to m_q = 0.5)."""
        excluded = set(exclude_kcs)
        best_kc: str | None = None
        best_u = -1.0
        for kid in self.all_kc_ids:
            if kid in excluded:
                continue
            u = binary_entropy(mastery.get(kid, 0.5))
            if u >= min_entropy and u > best_u:
                best_u = u
                best_kc = kid
        return best_kc

    def top_states(self, dist: dict[str, float], k: int = 5) -> list[dict[str, object]]:
        """Top-k most probable legal knowledge states (for single-space UI visualization)."""
        norm = self.ensure_valid_distribution(dist)
        if self.is_factorized:
            return []
        blk = self.blocks[0]
        scored = [
            (norm[sk], mask, sk)
            for sk, mask in zip(blk.state_keys, blk.states)
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {
                "state_key": sk,
                "probability": round(prob, 4),
                "kcs": blk.state_members(mask),
                "count": len(blk.state_members(mask)),
            }
            for prob, mask, sk in scored[:k]
        ]
