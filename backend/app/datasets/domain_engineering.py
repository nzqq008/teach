from __future__ import annotations

from app.datasets.builder import build_domain_kb, build_learner_profile

RAW_TEXT = """
## Dynamic Programming and Optimal Substructure
Dynamic Programming (DP) solves optimization problems exhibiting both optimal substructure and overlapping subproblems. Optimal substructure means an optimal solution to the overall problem can be constructed from optimal solutions to its subproblems, while overlapping subproblems mean the same subproblem states recur exponentially in naive recursion.
Common pitfall: Confusing DP with Greedy algorithms. A greedy choice makes a locally optimal decision without revisiting subproblems, which fails when local choices couple with future constraints (for example, 0/1 Knapsack with arbitrary item weights).

## State Transition and Memoization vs Tabulation
Every DP formulation requires defining a minimal sufficient state $dp[i][c]$, a recurrence transition, and base cases. Top-down memoization caches recursive calls on demand, whereas bottom-up tabulation fills states in topological order of dependency.
Mechanism: Space optimization (rolling arrays) works only when transitions from layer $i$ depend strictly on layer $i-1$; iterating capacity $c$ backward in 0/1 Knapsack prevents reusing the same item multiple times in a single layer.

## Shortest Paths and Bellman-Ford Relaxation
In weighted graphs with negative edge weights (but no negative cycles), Dijkstra's greedy relaxation fails because an already finalized vertex may later be improved via a negative edge. Bellman-Ford applies DP over path length $k$: $dist_k[v] = \\min(dist_{k-1}[v], \\min_{(u,v)\\in E}(dist_{k-1}[u] + w(u,v)))$ for $k = 1 \\dots |V|-1$.
Common pitfall: Running Dijkstra on graphs with negative edges assuming re-visiting nodes is unnecessary, or forgetting that a $|V|$-th relaxation pass detects reachable negative-weight cycles.

## Amortized Analysis and Potential Method
Amortized analysis bounds the average cost per operation over any worst-case sequence of $n$ operations, even when individual operations occasionally trigger expensive work (such as dynamic array doubling). Under the potential method, amortized cost is $\\hat{c}_i = c_i + \\Phi(D_i) - \\Phi(D_{i-1})$ where $\\Phi(D_0) = 0$ and $\\Phi(D_i) \\ge 0$.
Mechanism: Because $\\sum_{i=1}^n \\hat{c}_i = \\sum_{i=1}^n c_i + \\Phi(D_n) - \\Phi(D_0) \\ge \\sum_{i=1}^n c_i$, any valid non-negative potential function strictly upper-bounds total actual cost.

## NP-Completeness and Polynomial Reductions
A decision problem $B$ is NP-hard if every problem in NP reduces to $B$ in polynomial time; $B$ is NP-complete if $B \\in \\text{NP}$ and $B$ is NP-hard. To prove $B$ is NP-hard, we construct a polynomial-time reduction $A \\le_p B$ from a known NP-complete problem $A$ (such as 3-SAT) to $B$.
Common pitfall: Reversing the reduction direction ($B \\le_p A$ instead of $A \\le_p B$). Reducing your new problem $B$ to 3-SAT only proves $B$ is no harder than 3-SAT, NOT that $B$ is NP-hard.
"""

SPEC = {
    "kb_id": "engineering_algorithms",
    "name": "Algorithms & Computational Complexity",
    "domain": "Engineering",
    "description": "Computer science foundations connecting dynamic programming, graph shortest paths, amortized analysis, and NP-completeness reductions.",
    "doc_id": "algo_ch1",
    "doc_title": "Algorithms & Complexity Core Notes",
    "raw_content": RAW_TEXT,
    "concepts": [
        {
            "concept_id": "dp_substructure",
            "name": "DP & Optimal Substructure",
            "summary": "Optimal substructure plus overlapping subproblems distinguishing DP from greedy heuristics.",
            "difficulty_base": -0.4,
            "key_formulas": ["dp[i][c] = \\max(dp[i-1][c], dp[i-1][c-w_i] + v_i)"],
            "common_misconceptions": ["Assuming greedy value-to-weight ratio always solves 0/1 Knapsack."],
            "keywords": ["dynamic programming", "optimal substructure", "overlapping", "greedy", "knapsack"],
        },
        {
            "concept_id": "state_transition",
            "name": "State Transition & Rolling Arrays",
            "summary": "Minimal sufficient state design, topological dependency order, and backward capacity iteration.",
            "difficulty_base": 0.0,
            "key_formulas": ["dp[c] \\leftarrow \\max(dp[c], dp[c-w_i] + v_i)"],
            "common_misconceptions": ["Iterating capacity forward in 1D 0/1 Knapsack, accidentally turning it into unbounded knapsack."],
            "keywords": ["memoization", "tabulation", "rolling", "transition", "backward"],
        },
        {
            "concept_id": "bellman_ford",
            "name": "Bellman-Ford & Shortest Paths",
            "summary": "Edge-count DP relaxation handling negative weights and detecting negative cycles on pass |V|.",
            "difficulty_base": 0.25,
            "key_formulas": ["dist_k[v] = \\min(dist_{k-1}[v], dist_{k-1}[u] + w(u,v))"],
            "common_misconceptions": ["Using Dijkstra's algorithm when negative edge weights exist."],
            "keywords": ["bellman-ford", "dijkstra", "negative", "relaxation", "shortest path"],
        },
        {
            "concept_id": "amortized_potential",
            "name": "Amortized Analysis & Potential Method",
            "summary": "Worst-case sequence cost bounding via potential function Φ(D_i) >= 0.",
            "difficulty_base": 0.45,
            "key_formulas": ["\\hat{c}_i = c_i + \\Phi(D_i) - \\Phi(D_{i-1})"],
            "common_misconceptions": ["Confusing amortized worst-case guarantees with average-case probabilistic runtime."],
            "keywords": ["amortized", "potential", "doubling", "sequence"],
        },
        {
            "concept_id": "np_reductions",
            "name": "NP-Completeness & Reductions",
            "summary": "Proving NP-hardness via polynomial reduction A <=_p B from known NP-complete problem A.",
            "difficulty_base": 0.85,
            "key_formulas": ["A \\le_p B"],
            "common_misconceptions": ["Reducing the target problem B to 3-SAT instead of reducing 3-SAT to B."],
            "keywords": ["np-complete", "np-hard", "reduction", "3-sat"],
        },
    ],
    "edges": [
        {"source_id": "dp_substructure", "target_id": "state_transition", "relation": "prerequisite_of", "bridge_explanation": "Optimal substructure defines the recurrence that state transitions and rolling arrays implement."},
        {"source_id": "state_transition", "target_id": "bellman_ford", "relation": "applies_to", "bridge_explanation": "Bellman-Ford is a direct bottom-up DP over path length k using edge-relaxation transitions."},
        {"source_id": "dp_substructure", "target_id": "np_reductions", "relation": "contrasts_with", "bridge_explanation": "0/1 Knapsack is pseudo-polynomial via DP yet NP-complete in input bit-length."},
        {"source_id": "state_transition", "target_id": "amortized_potential", "relation": "couples_with", "bridge_explanation": "Both rely on invariant tracking across discrete transitions—dependency order in DP and potential energy in amortized analysis."},
    ],
}

LEARNER_SPEC = {
    "learner_id": "student_eng_marcus",
    "name": "Marcus (CS Junior)",
    "kb_id": "engineering_algorithms",
    "domain": "Engineering",
    "background": "Experienced in Python coding and basic data structures, struggling with formal algorithm proofs and reductions.",
    "learning_style": "Prefers concrete counterexamples, state-trace tables, and code-verified reasoning.",
    "analogy_domains": ["version control graphs", "warehouse inventory", "network routing"],
    "goal": "Prepare for technical interviews and graduate algorithms exams.",
    "theta_ability": 0.05,
    "mastery": {"dp_substructure": 0.72, "state_transition": 0.44, "bellman_ford": 0.48, "amortized_potential": 0.35, "np_reductions": 0.26},
    "misconceptions": [
        {"concept_id": "state_transition", "description": "Iterates capacity forward in 1D 0/1 Knapsack without realizing it reuses items.", "error_type": "procedural", "severity": 0.78, "evidence": "Got inflated value in 1D knapsack implementation."},
        {"concept_id": "np_reductions", "description": "Reduces the new problem B to 3-SAT instead of reducing 3-SAT to B when proving NP-hardness.", "error_type": "conceptual", "severity": 0.85, "evidence": "Wrote B <=_p 3-SAT in homework proof."},
    ],
}

SEED_QUESTIONS = [
    "When compressing 0/1 Knapsack to a 1D array, why does iterating capacity c forward break the solution, and how does this connect to Bellman-Ford's k-layer relaxation?",
    "To prove a new scheduling problem B is NP-hard, I wrote a polynomial reduction from B to 3-SAT. Why did my professor say the direction is backwards?",
]

KB = build_domain_kb(SPEC)
LEARNER = build_learner_profile(LEARNER_SPEC)
