from __future__ import annotations

from app.datasets.builder import build_domain_kb, build_learner_profile

RAW_TEXT = """
## Utilitarianism and Consequentialist Aggregation
Classical act utilitarianism (Bentham, Mill) evaluates an action solely by its expected net utility—aggregate well-being minus suffering—across all affected sentient beings. Rule utilitarianism instead evaluates general moral rules by the consequences of widespread adoption.
Common pitfall: Assuming utilitarianism permits arbitrary selfishness. In fact, utilitarianism is strictly impartial: each person's utility counts equally, which can demand heavy personal sacrifice when aggregate welfare increases.

## Kantian Deontology and the Categorical Imperative
Immanuel Kant's deontological ethics grounds moral duty in rational autonomy rather than consequences. The Formula of Universal Law requires acting only on maxims you can consistently will to become universal law; the Formula of Humanity forbids treating any rational agent merely as a means to an end, rather than always also as an end in themselves.
Mechanism: Lying to secure a false promise fails the Universal Law test via a contradiction in conception: if everyone made false promises, the institution of promising itself would collapse.

## Rawlsian Justice and the Veil of Ignorance
John Rawls models fair social institutions through the Original Position behind a Veil of Ignorance, where deliberators do not know their own wealth, talents, class, or social status. Rational agents behind the veil adopt two principles: (1) Equal Basic Liberties, and (2) the Difference Principle, permitting social and economic inequalities only if they work to the greatest benefit of the least-advantaged members of society.
Common pitfall: Confusing the Difference Principle with strict egalitarianism (forcing identical outcomes) or with utilitarian average-wealth maximization (which could sacrifice the worst-off to boost the average).

## Virtue Ethics and Practical Wisdom (Phronesis)
Aristotelian virtue ethics shifts focus from isolated acts or rules to stable character traits (virtues) cultivated through habit. Each virtue represents a context-sensitive mean between extremes of deficiency and excess (e.g., courage between cowardice and recklessness), guided by practical wisdom (phronesis) toward human flourishing (eudaimonia).
Mechanism: Unlike rigid rule-following, phronesis integrates moral perception of concrete circumstances with character excellence.

## Reflective Equilibrium and Moral Trade-offs
John Rawls introduced Reflective Equilibrium as a coherentist method of ethical justification: we iteratively adjust our considered moral judgments on concrete cases and our general theoretical principles until both achieve mutual coherence.
Mechanism: When Kantian rights constraints clash with utilitarian aggregate welfare in high-stakes policy dilemmas (such as pandemic triage or algorithmic fairness), reflective equilibrium tests whether principles or intuitions must be refined.
"""

SPEC = {
    "kb_id": "humanities_ethics",
    "name": "Moral & Political Philosophy",
    "domain": "Humanities",
    "description": "Normative ethics and political philosophy comparing utilitarianism, Kantian deontology, Rawlsian justice, virtue ethics, and reflective equilibrium.",
    "doc_id": "ethics_ch1",
    "doc_title": "Normative Ethics & Justice Core Notes",
    "raw_content": RAW_TEXT,
    "concepts": [
        {
            "concept_id": "utilitarianism",
            "name": "Utilitarianism (Act vs Rule)",
            "summary": "Impartial maximization of aggregate welfare, distinguishing act evaluation from rule adoption.",
            "difficulty_base": -0.45,
            "key_formulas": [],
            "common_misconceptions": ["Equating utilitarianism with egoism or ignoring impartiality."],
            "keywords": ["utilitarianism", "consequentialist", "utility", "bentham", "mill", "rule"],
        },
        {
            "concept_id": "kantian_deontology",
            "name": "Kantian Deontology",
            "summary": "Duty-based ethics grounded in Universal Law and treating humanity as an end in itself.",
            "difficulty_base": 0.0,
            "key_formulas": [],
            "common_misconceptions": ["Assuming Kant forbids ever benefiting from another person (ignoring the word 'merely')."],
            "keywords": ["kant", "deontology", "categorical imperative", "maxim", "means"],
        },
        {
            "concept_id": "rawls_justice",
            "name": "Rawlsian Justice & Difference Principle",
            "summary": "Fairness chosen behind the Veil of Ignorance prioritizing equal liberties and the least-advantaged.",
            "difficulty_base": 0.25,
            "key_formulas": [],
            "common_misconceptions": ["Confusing the Difference Principle with strict equality of outcome or average utilitarianism."],
            "keywords": ["rawls", "veil of ignorance", "difference principle", "least-advantaged"],
        },
        {
            "concept_id": "virtue_ethics",
            "name": "Virtue Ethics & Phronesis",
            "summary": "Character-centered ethics seeking eudaimonia via the golden mean and practical wisdom.",
            "difficulty_base": 0.15,
            "key_formulas": [],
            "common_misconceptions": ["Treating the Aristotelian mean as a mechanical arithmetic midpoint rather than context-sensitive phronesis."],
            "keywords": ["virtue", "aristotle", "phronesis", "eudaimonia", "mean"],
        },
        {
            "concept_id": "reflective_equilibrium",
            "name": "Reflective Equilibrium",
            "summary": "Iterative mutual adjustment between considered case judgments and general moral principles.",
            "difficulty_base": 0.65,
            "key_formulas": [],
            "common_misconceptions": ["Treating reflective equilibrium as mere relativism instead of disciplined coherence testing."],
            "keywords": ["reflective equilibrium", "coherence", "trade-off", "triage", "dilemma"],
        },
    ],
    "edges": [
        {"source_id": "utilitarianism", "target_id": "kantian_deontology", "relation": "contrasts_with", "bridge_explanation": "Utilitarianism aggregates outcomes across persons, whereas Kantian deontology protects individual rational agency as an inviolable constraint."},
        {"source_id": "kantian_deontology", "target_id": "rawls_justice", "relation": "prerequisite_of", "bridge_explanation": "Rawls's Veil of Ignorance operationalizes Kantian impartiality and respect for separate persons in institutional design."},
        {"source_id": "utilitarianism", "target_id": "rawls_justice", "relation": "contrasts_with", "bridge_explanation": "The Difference Principle rejects sacrificing the worst-off even when doing so raises average utility."},
        {"source_id": "rawls_justice", "target_id": "reflective_equilibrium", "relation": "couples_with", "bridge_explanation": "Reflective equilibrium is the justificatory method testing principles chosen behind the Veil against considered judgments."},
    ],
}

LEARNER_SPEC = {
    "learner_id": "student_hum_claire",
    "name": "Claire (Philosophy & Policy Major)",
    "kb_id": "humanities_ethics",
    "domain": "Humanities",
    "background": "Strong essay writer interested in AI policy and bioethics, sometimes blurs normative frameworks under pressure.",
    "learning_style": "Prefers side-by-side framework matrices, real policy dilemmas, and crisp conceptual distinctions.",
    "analogy_domains": ["constitutional law", "healthcare triage", "urban planning"],
    "goal": "Analyze complex policy dilemmas rigorously across ethical frameworks without conflating theories.",
    "theta_ability": -0.05,
    "mastery": {"utilitarianism": 0.76, "kantian_deontology": 0.52, "rawls_justice": 0.38, "virtue_ethics": 0.60, "reflective_equilibrium": 0.32},
    "misconceptions": [
        {"concept_id": "rawls_justice", "description": "Assumes Rawls's Difference Principle requires strictly equal incomes for everyone.", "error_type": "conceptual", "severity": 0.80, "evidence": "Stated Rawls bans any inequality in seminar debate."},
        {"concept_id": "kantian_deontology", "description": "Thinks Kantian ethics forbids hiring or relying on others in any way, missing 'merely as a means'.", "error_type": "conceptual", "severity": 0.70, "evidence": "Claimed commercial contracts violate the Formula of Humanity."},
    ],
}

SEED_QUESTIONS = [
    "Does Rawls's Difference Principle forbid all income inequality, and how does its reasoning behind the Veil of Ignorance differ from utilitarianism?",
    "If a city uses an algorithm that slightly lowers average wait times but harms the poorest neighborhood, how would Kantian deontology and Rawlsian reflective equilibrium diagnose the trade-off?",
]

KB = build_domain_kb(SPEC)
LEARNER = build_learner_profile(LEARNER_SPEC)
