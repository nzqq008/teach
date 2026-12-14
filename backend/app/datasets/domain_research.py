from __future__ import annotations

from app.datasets.builder import build_domain_kb, build_learner_profile

RAW_TEXT = """
## Scaled Dot-Product Attention and Variance Scaling
Transformer self-attention computes $\\text{Attention}(Q, K, V) = \\text{softmax}\\left(\\frac{QK^T}{\\sqrt{d_k}}\\right)V$. Dividing by $\\sqrt{d_k}$ keeps the variance of dot products at $O(1)$ when components of $Q$ and $K$ have unit variance, preventing softmax from saturating into near-zero gradient regions.
Common pitfall: Thinking $\\sqrt{d_k}$ scaling merely normalizes output magnitude for convenience. Without it, large $d_k$ pushes dot products to extreme magnitudes where softmax approaches a one-hot step function and backpropagation gradients vanish.

## KV-Cache and Memory-Bandwidth Bottleneck
During autoregressive decoding of sequence length $L$, caching past Key and Value projections avoids recomputing $O(L^2)$ attention from scratch, reducing per-token compute to $O(L)$. However, loading the KV cache from HBM at every decoding step makes inference memory-bandwidth bound rather than compute bound.
Mechanism: Grouped-Query Attention (GQA) shares K/V heads across multiple query heads, shrinking KV-cache footprint and memory reads while preserving most Multi-Head Attention quality.

## RoPE (Rotary Position Embeddings) and Length Extrapolation
Rotary Position Embeddings encode token position $m$ by rotating query and key pairs by angle $m\\theta_i$. Because $\\langle R_m q, R_n k \\rangle = q^T R_{n-m} k$, the attention dot product depends purely on relative distance $n - m$.
Common pitfall: Assuming RoPE automatically extrapolates infinitely beyond training context length. High-frequency vs low-frequency phase combinations unseen during training cause attention entropy explosion unless frequency scaling (such as NTK-aware or YaRN scaling) is applied.

## Direct Preference Optimization (DPO) vs RLHF
Standard RLHF trains a reward model and optimizes policy $\\pi_\\theta$ via PPO with a KL penalty against reference policy $\\pi_{\\text{ref}}$. DPO exploits the closed-form optimal policy $r^*(x,y) = \\beta \\log \\frac{\\pi^*(y|x)}{\\pi_{\\text{ref}}(y|x)} + \\beta \\log Z(x)$ to optimize preferences directly via binary cross-entropy over $\\beta \\log \\frac{\\pi_\\theta(y_w|x)}{\\pi_{\\text{ref}}(y_w|x)} - \\beta \\log \\frac{\\pi_\\theta(y_l|x)}{\\pi_{\\text{ref}}(y_l|x)}$.
Common pitfall: Assuming DPO eliminates the need for a reference model or never suffers from reward hacking—in practice, offline DPO can still overfit out-of-distribution completions and push down both chosen and rejected log-probabilities if $\\beta$ is poorly tuned.

## Test-Time Compute Scaling and Process Verification
Inference-time scaling allocates additional compute during generation via Best-of-N sampling, Monte Carlo Tree Search, or verifier-guided revision loops. Process Reward Models (PRMs) or deterministic execution verifiers (e.g., code/symbolic sandboxes) outperform outcome-only checks by localizing the exact step where reasoning diverges.
Mechanism: Combining a strong generator with an independent verifier shifts the accuracy-compute Pareto frontier upward far more efficiently than unguided single-pass decoding.
"""

SPEC = {
    "kb_id": "research_llm_systems",
    "name": "Frontier LLM Architecture & Post-Training",
    "domain": "Frontier Research",
    "description": "Graduate-level LLM systems covering scaled attention, KV-cache bottlenecks, RoPE, DPO alignment, and test-time compute verification.",
    "doc_id": "llm_ch1",
    "doc_title": "Modern LLM Architecture & Alignment Notes",
    "raw_content": RAW_TEXT,
    "concepts": [
        {
            "concept_id": "scaled_attention",
            "name": "Scaled Dot-Product Attention",
            "summary": "1/sqrt(d_k) variance stabilization preventing softmax saturation and vanishing gradients.",
            "difficulty_base": -0.2,
            "key_formulas": ["\\text{Attention}(Q,K,V)=\\text{softmax}\\left(\\frac{QK^T}{\\sqrt{d_k}}\\right)V"],
            "common_misconceptions": ["Treating 1/sqrt(d_k) as cosmetic scaling rather than gradient-vanishing prevention."],
            "keywords": ["attention", "softmax", "variance", "d_k", "gradient"],
        },
        {
            "concept_id": "kv_cache_gqa",
            "name": "KV-Cache & GQA Bandwidth",
            "summary": "Autoregressive KV caching trades compute for HBM memory bandwidth, mitigated by GQA.",
            "difficulty_base": 0.15,
            "key_formulas": ["\\text{Memory} \\propto 2 \\cdot L \\cdot n_{kv} \\cdot d_h"],
            "common_misconceptions": ["Assuming autoregressive decoding with KV cache is always GPU FLOPs-bound."],
            "keywords": ["kv-cache", "kv cache", "bandwidth", "gqa", "hbm", "decoding"],
        },
        {
            "concept_id": "rope_extrapolation",
            "name": "RoPE & Length Extrapolation",
            "summary": "Relative-distance rotation inner products and why out-of-range context requires frequency scaling.",
            "difficulty_base": 0.45,
            "key_formulas": ["\\langle R_m q, R_n k \\rangle = q^T R_{n-m} k"],
            "common_misconceptions": ["Believing relative position encoding guarantees zero-shot infinite context extrapolation."],
            "keywords": ["rope", "rotary", "relative", "extrapolation", "yarn"],
        },
        {
            "concept_id": "dpo_alignment",
            "name": "DPO vs RLHF Alignment",
            "summary": "Closed-form implicit reward parameterization replacing PPO while still depending on π_ref and β.",
            "difficulty_base": 0.65,
            "key_formulas": ["r^*(x,y)=\\beta\\log\\frac{\\pi^*(y|x)}{\\pi_{ref}(y|x)}+\\beta\\log Z(x)"],
            "common_misconceptions": ["Assuming DPO removes the reference model or is immune to likelihood displacement."],
            "keywords": ["dpo", "rlhf", "ppo", "kl", "preference", "reference"],
        },
        {
            "concept_id": "test_time_verification",
            "name": "Test-Time Compute & Verification",
            "summary": "Verifier-guided revision and step-level checking improving reasoning Pareto efficiency.",
            "difficulty_base": 0.55,
            "key_formulas": [],
            "common_misconceptions": ["Assuming longer unverified Chain-of-Thought always beats shorter verifier-checked loops."],
            "keywords": ["test-time", "verifier", "prm", "best-of-n", "pareto"],
        },
    ],
    "edges": [
        {"source_id": "scaled_attention", "target_id": "kv_cache_gqa", "relation": "prerequisite_of", "bridge_explanation": "Attention's Q, K, V projections define the exact K/V tensors stored and streamed in KV-cache decoding."},
        {"source_id": "scaled_attention", "target_id": "rope_extrapolation", "relation": "couples_with", "bridge_explanation": "RoPE rotates Q and K right before the scaled dot product so scores depend on relative offset n-m."},
        {"source_id": "dpo_alignment", "target_id": "test_time_verification", "relation": "couples_with", "bridge_explanation": "Training-time alignment (DPO) and inference-time verification jointly govern reasoning reliability."},
        {"source_id": "kv_cache_gqa", "target_id": "test_time_verification", "relation": "applies_to", "bridge_explanation": "Efficient KV-cache sharing directly enables higher Best-of-N and multi-step test-time verification budgets."},
    ],
}

LEARNER_SPEC = {
    "learner_id": "student_res_mei",
    "name": "Mei (AI Research Master's)",
    "kb_id": "research_llm_systems",
    "domain": "Frontier Research",
    "background": "Experienced PyTorch engineer diving into Transformer internals, inference systems, and post-training.",
    "learning_style": "Prefers mathematical derivations backed by systems-level hardware intuition and ablation comparisons.",
    "analogy_domains": ["GPU memory hierarchy", "signal processing", "control theory"],
    "goal": "Design efficient long-context reasoning agents with verifiable test-time compute.",
    "theta_ability": 0.25,
    "mastery": {"scaled_attention": 0.74, "kv_cache_gqa": 0.45, "rope_extrapolation": 0.36, "dpo_alignment": 0.40, "test_time_verification": 0.55},
    "misconceptions": [
        {"concept_id": "kv_cache_gqa", "description": "Assumes decoding speed with KV-cache is limited by matrix-multiply FLOPs rather than HBM memory bandwidth.", "error_type": "conceptual", "severity": 0.80, "evidence": "Tried increasing batch=1 compute utilization without reducing KV reads."},
        {"concept_id": "dpo_alignment", "description": "Thinks DPO completely removes the reference policy π_ref from training.", "error_type": "conceptual", "severity": 0.76, "evidence": "Omitted reference log-probs in DPO loss sketch."},
    ],
}

SEED_QUESTIONS = [
    "With KV-caching enabled, why is single-stream autoregressive decoding still slow on modern GPUs, and how does GQA connect to test-time Best-of-N verification budgets?",
    "Why does DPO still require the reference policy π_ref in its loss, and what happens if β is set too small or training goes out-of-distribution?",
]

KB = build_domain_kb(SPEC)
LEARNER = build_learner_profile(LEARNER_SPEC)
