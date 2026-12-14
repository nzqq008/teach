from __future__ import annotations

from app.datasets.builder import build_domain_kb, build_learner_profile

RAW_TEXT = """
## Net Present Value and Time Value of Money
A dollar today is worth more than a dollar tomorrow due to opportunity cost and risk. Net Present Value (NPV) discounts expected future free cash flows $FCF_t$ at the risk-adjusted discount rate $r$: $\\text{NPV} = -I_0 + \\sum_{t=1}^T \\frac{FCF_t}{(1+r)^t}$. Under capital market efficiency, projects with $\\text{NPV} > 0$ create shareholder value.
Common pitfall: Relying blindly on Internal Rate of Return (IRR) when comparing mutually exclusive projects of different scale or timing. A smaller project can have a higher IRR yet generate far less absolute wealth (lower NPV) than a larger project.

## WACC and Capital Structure (Modigliani-Miller)
Weighted Average Cost of Capital blends after-tax cost of debt and cost of equity by market-value weights: $\\text{WACC} = \\frac{E}{V} r_E + \\frac{D}{V} r_D (1 - \\tau_c)$, where $\\tau_c$ is the corporate tax rate. In frictionless markets (Modigliani-Miller Proposition I), capital structure does not affect firm value; with corporate taxes, the interest tax shield adds value while financial distress costs offset excessive leverage.
Common pitfall: Using book-value equity instead of market-value equity weights in WACC, or forgetting the $(1 - \\tau_c)$ tax shield adjustment on debt cost.

## CAPM and Systematic vs Idiosyncratic Risk
The Capital Asset Pricing Model prices expected equity return solely on non-diversifiable systematic risk $\\beta$: $r_E = r_f + \\beta (E[R_m] - r_f)$. Diversifiable (idiosyncratic) project risk does not command a higher discount rate in diversified portfolios; instead, it should be reflected in expected cash flows $E[FCF_t]$.
Mechanism: Increasing financial leverage raises equity beta $\\beta_E = \\beta_A (1 + (1-\\tau_c)D/E)$, which raises $r_E$ even though debt itself looks cheaper than equity.

## Real Options and Managerial Flexibility
Static DCF/NPV assumes a rigid 'now-or-never' commitment. Real options analysis recognizes that managerial flexibility—the option to defer, expand, or abandon a project after uncertainty resolves—creates asymmetric upside value analogous to financial call/put options: $\\text{Expanded NPV} = \\text{Static NPV} + \\text{Option Value}$.
Mechanism: Higher volatility reduces static NPV (via higher risk) only when downside cannot be truncated, whereas higher volatility can increase real option value when management can abandon bad states.

## Unit Economics, LTV/CAC, and Contribution Margin
SaaS and platform businesses evaluate sustainable growth through Customer Lifetime Value ($\\text{LTV} = \\frac{\\text{ARPU} \\times \\text{Gross Margin}}{\\text{Churn Rate}}$) relative to Customer Acquisition Cost (CAC), alongside payback period.
Common pitfall: Computing LTV using gross revenue instead of contribution/gross margin, or ignoring that scaling into harder customer segments increases marginal CAC while raising churn.
"""

SPEC = {
    "kb_id": "business_finance",
    "name": "Corporate Finance & Valuation",
    "domain": "Business",
    "description": "Quantitative corporate finance linking NPV/IRR, WACC, CAPM systematic risk, real options, and SaaS unit economics.",
    "doc_id": "fin_ch1",
    "doc_title": "Corporate Finance & Strategy Core Notes",
    "raw_content": RAW_TEXT,
    "concepts": [
        {
            "concept_id": "npv_irr",
            "name": "NPV vs IRR Decision Rules",
            "summary": "Discounted cash flow wealth creation NPV > 0 and why IRR can misrank mutually exclusive projects.",
            "difficulty_base": -0.35,
            "key_formulas": ["\\text{NPV} = -I_0 + \\sum_{t=1}^T \\frac{FCF_t}{(1+r)^t}"],
            "common_misconceptions": ["Always choosing the higher IRR project over higher NPV for mutually exclusive projects."],
            "keywords": ["npv", "irr", "discount", "cash flow", "mutually exclusive"],
        },
        {
            "concept_id": "wacc_structure",
            "name": "WACC & Capital Structure",
            "summary": "Market-value weighted cost of capital incorporating the debt interest tax shield (1 - τ_c).",
            "difficulty_base": 0.1,
            "key_formulas": ["\\text{WACC} = \\frac{E}{V}r_E + \\frac{D}{V}r_D(1-\\tau_c)"],
            "common_misconceptions": ["Assuming adding cheaper debt automatically lowers WACC without raising r_E or distress risk."],
            "keywords": ["wacc", "capital structure", "tax shield", "modigliani", "leverage"],
        },
        {
            "concept_id": "capm_beta",
            "name": "CAPM & Systematic Risk",
            "summary": "Pricing equity cost r_E via market beta β while excluding diversifiable risk from the discount rate.",
            "difficulty_base": 0.2,
            "key_formulas": ["r_E = r_f + \\beta(E[R_m] - r_f)", "\\beta_E = \\beta_A(1 + (1-\\tau_c)D/E)"],
            "common_misconceptions": ["Adding a fudge factor to the discount rate for diversifiable project-specific risk."],
            "keywords": ["capm", "beta", "systematic", "idiosyncratic", "diversifiable"],
        },
        {
            "concept_id": "real_options",
            "name": "Real Options & Flexibility",
            "summary": "Asymmetric value of deferring, expanding, or abandoning investments under uncertainty.",
            "difficulty_base": 0.65,
            "key_formulas": ["\\text{Expanded NPV} = \\text{Static NPV} + \\text{Option Value}"],
            "common_misconceptions": ["Assuming higher uncertainty always lowers total project value when abandonment options exist."],
            "keywords": ["real options", "volatility", "abandon", "defer", "flexibility"],
        },
        {
            "concept_id": "unit_economics",
            "name": "Unit Economics & LTV/CAC",
            "summary": "Gross-margin-adjusted LTV vs marginal CAC and payback sustainability.",
            "difficulty_base": -0.1,
            "key_formulas": ["\\text{LTV} = \\frac{\\text{ARPU} \\times \\text{Gross Margin}}{\\text{Churn}}"],
            "common_misconceptions": ["Using top-line revenue instead of gross margin in LTV calculations."],
            "keywords": ["ltv", "cac", "churn", "gross margin", "unit economics"],
        },
    ],
    "edges": [
        {"source_id": "capm_beta", "target_id": "wacc_structure", "relation": "prerequisite_of", "bridge_explanation": "CAPM determines the cost of equity r_E that feeds directly into WACC."},
        {"source_id": "wacc_structure", "target_id": "npv_irr", "relation": "prerequisite_of", "bridge_explanation": "WACC serves as the risk-adjusted discount rate r for average-risk corporate NPV valuation."},
        {"source_id": "npv_irr", "target_id": "real_options", "relation": "generalizes", "bridge_explanation": "Real options extend static DCF/NPV by pricing managerial flexibility under resolving uncertainty."},
        {"source_id": "npv_irr", "target_id": "unit_economics", "relation": "applies_to", "bridge_explanation": "Customer LTV is fundamentally the NPV of expected cohort gross-margin cash flows."},
    ],
}

LEARNER_SPEC = {
    "learner_id": "student_biz_david",
    "name": "David (MBA / Product Strategy)",
    "kb_id": "business_finance",
    "domain": "Business",
    "background": "Product manager entering corporate finance; intuitive with SaaS metrics but prone to shortcut rules in valuation.",
    "learning_style": "Prefers numerical worked checks, executive decision checklists, and startup-to-corporate analogies.",
    "analogy_domains": ["SaaS subscriptions", "product roadmaps", "venture portfolio"],
    "goal": "Master capital budgeting, WACC/CAPM coupling, and valuation trade-offs for strategic CFO reviews.",
    "theta_ability": 0.0,
    "mastery": {"npv_irr": 0.55, "wacc_structure": 0.38, "capm_beta": 0.42, "real_options": 0.30, "unit_economics": 0.78},
    "misconceptions": [
        {"concept_id": "wacc_structure", "description": "Believes replacing equity with cheaper debt always lowers WACC linearly because r_D < r_E.", "error_type": "conceptual", "severity": 0.84, "evidence": "Assumed r_E stays constant when D/E doubles."},
        {"concept_id": "npv_irr", "description": "Prefers a 40% IRR small project over a 20% IRR large project even when they are mutually exclusive.", "error_type": "procedural", "severity": 0.74, "evidence": "Ranked projects strictly by IRR."},
    ],
}

SEED_QUESTIONS = [
    "Since debt interest rate r_D is lower than equity cost r_E, why doesn't borrowing more automatically lower WACC without limit? How does CAPM beta link into this?",
    "Project A has 45% IRR and $120k NPV, while mutually exclusive Project B has 22% IRR and $350k NPV. Why is Project B better, and how would an option to abandon change static NPV?",
]

KB = build_domain_kb(SPEC)
LEARNER = build_learner_profile(LEARNER_SPEC)
