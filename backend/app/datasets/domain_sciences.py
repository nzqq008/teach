from __future__ import annotations

from app.datasets.builder import build_domain_kb, build_learner_profile

RAW_TEXT = """
## First Law and State Functions
The First Law of Thermodynamics states that internal energy change satisfies $\\Delta U = Q - W$, where $Q$ is heat added to the system and $W$ is work done by the system. Internal energy $U$ is a state function, whereas $Q$ and $W$ are path-dependent process quantities.
Common pitfall: Students often assume $\\Delta U = 0$ implies $Q = 0$ and $W = 0$. In an isothermal ideal-gas expansion, $\\Delta U = 0$ while $Q = W = nRT \\ln(V_2/V_1) \\neq 0$.

## Entropy and Second Law
Entropy change for a reversible process is defined as $dS = \\delta Q_{\\text{rev}} / T$. For any spontaneous process in an isolated system, $\\Delta S_{\\text{univ}} = \\Delta S_{\\text{sys}} + \\Delta S_{\\text{surr}} \\ge 0$.
Common pitfall: Confusing system entropy $\\Delta S_{\\text{sys}}$ with total universe entropy $\\Delta S_{\\text{univ}}$. Freezing water decreases $\\Delta S_{\\text{sys}} < 0$, yet remains spontaneous below $0^\\circ\\text{C}$ because heat released raises $\\Delta S_{\\text{surr}}$ even more.

## Carnot Efficiency and Reversible Cycles
A Carnot engine operating between hot reservoir $T_H$ and cold reservoir $T_C$ achieves the maximum theoretical efficiency $\\eta_{\\text{Carnot}} = 1 - T_C / T_H$, where temperatures must be in Kelvin.
Mechanism: Because $\\oint dS = 0$ around a reversible cycle, $Q_H / T_H = Q_C / T_C$, directly constraining maximum work extraction $W = Q_H - Q_C$.

## Gibbs Free Energy and Spontaneity
At constant temperature $T$ and pressure $P$, spontaneity is governed by Gibbs free energy $\\Delta G = \\Delta H - T\\Delta S$. A process is spontaneous when $\\Delta G < 0$, which is mathematically equivalent to $\\Delta S_{\\text{univ}} = -\\Delta G / T > 0$.
Common pitfall: Treating $\\Delta H < 0$ alone as sufficient for spontaneity, ignoring the $-T\\Delta S$ term at high temperatures.

## Boltzmann Distribution and Partition Function
In statistical mechanics, the probability of occupying microstate $i$ with energy $E_i$ at temperature $T$ is $P_i = e^{-E_i/(k_B T)} / Z$, where the canonical partition function is $Z = \\sum_j e^{-E_j/(k_B T)}$.
Mechanism: Macroscopic Helmholtz free energy links directly to $Z$ via $F = -k_B T \\ln Z$, bridging microscopic energy levels to macroscopic thermodynamic potentials.
"""

SPEC = {
    "kb_id": "sciences_thermo",
    "name": "Thermodynamics & Statistical Mechanics",
    "domain": "Sciences",
    "description": "University-level thermodynamics linking state functions, entropy, Carnot limits, Gibbs free energy, and Boltzmann statistics.",
    "doc_id": "thermo_ch1",
    "doc_title": "Thermodynamics & StatMech Core Notes",
    "raw_content": RAW_TEXT,
    "concepts": [
        {
            "concept_id": "first_law",
            "name": "First Law & State Functions",
            "summary": "Energy conservation ΔU = Q - W distinguishing state functions from path functions.",
            "difficulty_base": -0.5,
            "key_formulas": ["\\Delta U = Q - W", "W = nRT\\ln(V_2/V_1)"],
            "common_misconceptions": ["Assuming ΔU=0 means Q=0 and W=0 in isothermal processes."],
            "keywords": ["first law", "internal energy", "state function", "isothermal"],
        },
        {
            "concept_id": "entropy_second_law",
            "name": "Entropy & Second Law",
            "summary": "Reversible entropy dS = δQ_rev/T and isolated-system inequality ΔS_univ >= 0.",
            "difficulty_base": -0.1,
            "key_formulas": ["dS = \\delta Q_{rev}/T", "\\Delta S_{univ} \\ge 0"],
            "common_misconceptions": ["Equating ΔS_sys < 0 with non-spontaneity without checking ΔS_surr."],
            "keywords": ["entropy", "second law", "spontaneous", "freezing"],
        },
        {
            "concept_id": "carnot_efficiency",
            "name": "Carnot Efficiency",
            "summary": "Upper bound η = 1 - T_C/T_H derived from zero net entropy change in a reversible cycle.",
            "difficulty_base": 0.2,
            "key_formulas": ["\\eta = 1 - T_C/T_H"],
            "common_misconceptions": ["Plugging Celsius instead of Kelvin into η = 1 - T_C/T_H."],
            "keywords": ["carnot", "efficiency", "reservoir", "kelvin"],
        },
        {
            "concept_id": "gibbs_free_energy",
            "name": "Gibbs Free Energy",
            "summary": "Constant T,P spontaneity criterion ΔG = ΔH - TΔS < 0 equivalent to ΔS_univ > 0.",
            "difficulty_base": 0.35,
            "key_formulas": ["\\Delta G = \\Delta H - T\\Delta S", "\\Delta S_{univ} = -\\Delta G/T"],
            "common_misconceptions": ["Assuming exothermic ΔH < 0 always guarantees spontaneity at any T."],
            "keywords": ["gibbs", "enthalpy", "spontaneity", "ΔG"],
        },
        {
            "concept_id": "boltzmann_partition",
            "name": "Boltzmann Distribution & Partition Function",
            "summary": "Microstate probability P_i = exp(-E_i/k_BT)/Z and link F = -k_BT ln Z.",
            "difficulty_base": 0.75,
            "key_formulas": ["P_i = e^{-E_i/(k_B T)}/Z", "F = -k_B T \\ln Z"],
            "common_misconceptions": ["Forgetting the degeneracy/partition normalization Z when comparing state probabilities."],
            "keywords": ["boltzmann", "partition", "microstate", "helmholtz"],
        },
    ],
    "edges": [
        {"source_id": "first_law", "target_id": "entropy_second_law", "relation": "prerequisite_of", "bridge_explanation": "Heat transfer Q in the First Law defines reversible entropy change dS = δQ_rev/T."},
        {"source_id": "entropy_second_law", "target_id": "carnot_efficiency", "relation": "prerequisite_of", "bridge_explanation": "Zero cyclic entropy change ∮dS=0 directly derives η_Carnot = 1 - T_C/T_H."},
        {"source_id": "entropy_second_law", "target_id": "gibbs_free_energy", "relation": "prerequisite_of", "bridge_explanation": "Constant T,P entropy inequality ΔS_univ > 0 reformulates directly as ΔG = ΔH - TΔS < 0."},
        {"source_id": "gibbs_free_energy", "target_id": "boltzmann_partition", "relation": "couples_with", "bridge_explanation": "Macroscopic free energy connects to microscopic statistical mechanics via F = -k_BT ln Z."},
    ],
}

LEARNER_SPEC = {
    "learner_id": "student_sciences_lin",
    "name": "Lin (Physics Sophomore)",
    "kb_id": "sciences_thermo",
    "domain": "Sciences",
    "background": "Strong in calculus and mechanics, newly transitioning to thermodynamics and statistical physics.",
    "learning_style": "Prefers causal derivations, contrast tables, and concrete physical analogies.",
    "analogy_domains": ["hydraulics", "mechanical engines", "financial accounting"],
    "goal": "Master entropy, Gibbs spontaneity, and statistical partition functions for midterm exams.",
    "theta_ability": -0.15,
    "mastery": {"first_law": 0.78, "entropy_second_law": 0.42, "carnot_efficiency": 0.50, "gibbs_free_energy": 0.36, "boltzmann_partition": 0.28},
    "misconceptions": [
        {"concept_id": "entropy_second_law", "description": "Believes a process with ΔS_sys < 0 can never be spontaneous.", "error_type": "conceptual", "severity": 0.82, "evidence": "Asked why water freezes if entropy must increase."},
        {"concept_id": "gibbs_free_energy", "description": "Treats ΔH < 0 as sufficient for spontaneity without weighing -TΔS.", "error_type": "prerequisite_gap", "severity": 0.74, "evidence": "Ignored temperature dependence when predicting reaction spontaneity."},
    ],
}

SEED_QUESTIONS = [
    "Why can water freeze spontaneously at -10°C even though ice is more ordered and its entropy decreases? How does this connect to ΔG = ΔH - TΔS?",
    "If an ideal gas expands isothermally so ΔU = 0, why isn't both Q and W zero, and how does that relate to a Carnot cycle's hot isothermal step?",
]

KB = build_domain_kb(SPEC)
LEARNER = build_learner_profile(LEARNER_SPEC)
