from __future__ import annotations

import json
import uuid
from pathlib import Path

from app.calculus.kcs_data import KCS
from app.calculus.models import SimulatedStudentArchetype, TrueStudentState

CUSTOM_STUDENTS_PATH = Path(__file__).resolve().parents[2] / "data" / "custom_students.json"


def _build_archetypes() -> list[SimulatedStudentArchetype]:
    return [
        SimulatedStudentArchetype(
            id="stu_lim_chain",
            name="林晨（大一工科生 · 极限与链式求导薄弱）",
            tagline="爱套公式但不爱检前提，常在等价无穷小加减替换和链式求导漏内层上翻车。",
            background="高中数学基础中等，刚学完一元微积分上册，做题偏机械记忆。",
            learning_style="喜欢具体反例和分步纠错，听到几何直觉时领悟更快。",
            opening_topics=[
                "老师，我在算 lim(x->0)(tan x - sin x)/x^3 时，把 tan x 和 sin x 都换成 x 算出 0，但答案是 1/2，为什么不能这么换？",
                "另外复合函数求导和变上限积分求导我老是漏掉后面乘的那一项，能帮我理顺吗？",
            ],
            initial_state=TrueStudentState(
                turn=0,
                mastery={
                    "limit_concept": 0.62, "limit_computation": 0.50, "infinitesimal_equiv": 0.25, "continuity_ivp": 0.58,
                    "derivative_def": 0.48, "chain_product_rule": 0.32, "implicit_parametric": 0.30, "differential_approx": 0.45,
                    "mvt_rolle_lagrange": 0.42, "lhopital_rule": 0.35, "monotonicity_extrema": 0.55, "concavity_taylor": 0.38,
                    "antiderivative_basic": 0.52, "substitution_method": 0.40, "integration_by_parts": 0.45, "ftc_definite_integral": 0.30,
                },
                misconceptions={
                    "M03_equiv_infinitesimal_in_sum": 0.88,
                    "M07_chain_rule_drop_inner": 0.85,
                    "M13_lhopital_non_indeterminate": 0.78,
                    "M24_ftc_var_limit_drop_chain": 0.80,
                },
                learning_rate=0.28,
                persona_note="习惯直接套等价无穷小和洛必达，容易漏掉链式求导内层导数。",
            ),
        ),
        SimulatedStudentArchetype(
            id="stu_app_int",
            name="周宁（大一经管生 · 极值拐点与积分薄弱）",
            tagline="求导基本功尚可，但混淆驻点与极值、常忘区间端点，积分易拆乘积和漏换限。",
            background="偏应用导向，对极限和基础求导较熟，但对中值定理、极值判别和积分技巧混淆严重。",
            learning_style="需要清晰的条件清单与反例对比，容易把必要条件当充分条件。",
            opening_topics=[
                "老师，我一直觉得只要算出 f'(x0)=0 就一定是极值点、f''(x0)=0 就是拐点，为什么答案老说不对？",
                "还有定积分换元和分部积分我经常算错，尤其是乘积积分能不能拆开算？",
            ],
            initial_state=TrueStudentState(
                turn=0,
                mastery={
                    "limit_concept": 0.72, "limit_computation": 0.68, "infinitesimal_equiv": 0.60, "continuity_ivp": 0.55,
                    "derivative_def": 0.66, "chain_product_rule": 0.70, "implicit_parametric": 0.50, "differential_approx": 0.45,
                    "mvt_rolle_lagrange": 0.35, "lhopital_rule": 0.62, "monotonicity_extrema": 0.28, "concavity_taylor": 0.25,
                    "antiderivative_basic": 0.42, "substitution_method": 0.30, "integration_by_parts": 0.26, "ftc_definite_integral": 0.48,
                },
                misconceptions={
                    "M15_stationary_is_extremum": 0.90,
                    "M16_extrema_miss_endpoints": 0.82,
                    "M17_inflection_second_zero": 0.85,
                    "M19_integral_split_product": 0.84,
                    "M21_sub_forget_du_factor": 0.76,
                    "M23_ibp_sign_or_u_choice": 0.80,
                },
                learning_rate=0.26,
                persona_note="容易把 f'=0 当成极值充分条件，做积分时容易忘记 du 系数和分部积分减号。",
            ),
        ),
        SimulatedStudentArchetype(
            id="stu_concept_gap",
            name="陈宇（大一物理系 · 基础概念直觉偏差）",
            tagline="计算速度较快，但概念边界模糊：混同极限与点值、认为连续必可导、幂指函数硬套公式。",
            background="喜欢凭直觉跳过严格定义，计算常规题不错，但概念辨析和边界题失分严重。",
            learning_style="对严格定义和精准反例非常敏感，一旦被反例说服会迅速修正观念。",
            opening_topics=[
                "老师，如果函数在 x=1 处没有定义或者跳了一下，那它在这点的极限是不是就不存在或者等于 f(1) 呀？",
                "另外我觉得图像连着不断肯定处处能画切线吧，为什么 |x| 不行？还有 x^x 求导不是 x·x^(x-1) 吗？",
            ],
            initial_state=TrueStudentState(
                turn=0,
                mastery={
                    "limit_concept": 0.30, "limit_computation": 0.65, "infinitesimal_equiv": 0.58, "continuity_ivp": 0.28,
                    "derivative_def": 0.35, "chain_product_rule": 0.72, "implicit_parametric": 0.32, "differential_approx": 0.34,
                    "mvt_rolle_lagrange": 0.38, "lhopital_rule": 0.60, "monotonicity_extrema": 0.64, "concavity_taylor": 0.55,
                    "antiderivative_basic": 0.68, "substitution_method": 0.62, "integration_by_parts": 0.60, "ftc_definite_integral": 0.56,
                },
                misconceptions={
                    "M01_limit_equals_value": 0.88,
                    "M04_continuity_implies_diff": 0.86,
                    "M05_diff_def_step_mismatch": 0.75,
                    "M09_power_exp_misuse": 0.85,
                    "M11_diff_confuse_dy_delta_y": 0.78,
                },
                learning_rate=0.30,
                persona_note="直觉较强但忽视数学严格前提，常混淆连续/可导、Δy/dy 与极限/函数值。",
            ),
        ),
        SimulatedStudentArchetype(
            id="stu_advanced",
            name="苏晴（备考冲刺生 · 整体较强但有隐蔽陷阱）",
            tagline="整体基础扎实（0.75+），但仍残留非未定式误用洛必达、变限积分漏链式因子两处隐蔽坑。",
            background="已复习完一轮高数，目标是 90+，希望精准排查自己的隐蔽失分点。",
            learning_style="节奏快，喜欢被老师追问细节来暴露自己没意识到的漏洞。",
            opening_topics=[
                "老师，我高数基础题基本都会，但模拟考老是在极限和变上限积分的细节上丢分，你可以帮我查查漏洞吗？",
            ],
            initial_state=TrueStudentState(
                turn=0,
                mastery={
                    "limit_concept": 0.84, "limit_computation": 0.80, "infinitesimal_equiv": 0.76, "continuity_ivp": 0.82,
                    "derivative_def": 0.82, "chain_product_rule": 0.85, "implicit_parametric": 0.78, "differential_approx": 0.75,
                    "mvt_rolle_lagrange": 0.76, "lhopital_rule": 0.48, "monotonicity_extrema": 0.82, "concavity_taylor": 0.74,
                    "antiderivative_basic": 0.84, "substitution_method": 0.78, "integration_by_parts": 0.76, "ftc_definite_integral": 0.45,
                },
                misconceptions={
                    "M13_lhopital_non_indeterminate": 0.82,
                    "M24_ftc_var_limit_drop_chain": 0.80,
                },
                learning_rate=0.32,
                persona_note="整体掌握很好，但在洛必达前不检型别、变上限积分求导漏乘上限导数上有隐蔽习惯。",
            ),
        ),
        SimulatedStudentArchetype(
            id="stu_multivar_series",
            name="陈默（大一高数下 · 多元积分与级数薄弱）",
            tagline="一元微积分扎实（0.75+），但多元偏导/可微、极坐标雅可比、格林奇点与幂级数端点频频踩坑。",
            background="高数上学期考了 85 分，但高数下学多元函数、重积分、曲线曲面积分和无穷级数时经常把一元思维硬套过去。",
            learning_style="善于用一元微积分做类比迁移，喜欢通过经典反例看清多元和级数的新前提条件。",
            opening_topics=[
                "老师，我高数上还行，但高数下老翻车：比如 f(x,y)=xy/(x²+y²) 两个偏导都存在为什么还不连续？还有绕原点的格林公式为什么不能直接算成 0？",
                "极坐标算二重积分我总忘乘 r，求幂级数收敛域算出 R 之后也经常漏看左右端点。",
            ],
            initial_state=TrueStudentState(
                turn=0,
                mastery={
                    "limit_concept": 0.78, "limit_computation": 0.80, "infinitesimal_equiv": 0.75, "continuity_ivp": 0.76,
                    "derivative_def": 0.78, "chain_product_rule": 0.82, "implicit_parametric": 0.74, "differential_approx": 0.72,
                    "mvt_rolle_lagrange": 0.72, "lhopital_rule": 0.76, "monotonicity_extrema": 0.78, "concavity_taylor": 0.72,
                    "antiderivative_basic": 0.80, "substitution_method": 0.78, "integration_by_parts": 0.74, "ftc_definite_integral": 0.75,
                    "ode_separable_linear": 0.52, "ode_second_const": 0.36, "ode_modeling": 0.44,
                    "multi_limit_cont": 0.32, "multi_partial_diff": 0.35, "multi_chain_implicit": 0.42, "multi_extrema_lagrange": 0.45,
                    "double_integral_rect": 0.40, "double_integral_polar": 0.34, "triple_integral": 0.36,
                    "line_integral_green": 0.28, "surface_integral_gauss": 0.34, "stokes_vector_field": 0.35,
                    "series_convergence": 0.38, "series_abs_cond": 0.36, "power_fourier_series": 0.30,
                },
                misconceptions={
                    "M26_ode_repeated_root_no_x": 0.78,
                    "M28_partial_exists_implies_diff": 0.86,
                    "M31_polar_forget_jacobian_r": 0.82,
                    "M32_green_ignore_singularity": 0.88,
                    "M36_power_series_miss_endpoints": 0.84,
                },
                learning_rate=0.28,
                persona_note="一元微积分功底好，但习惯把一元直觉直接套到多元、重积分、曲面积分和无穷级数上。",
            ),
        ),
    ]


STUDENT_ARCHETYPES: list[SimulatedStudentArchetype] = _build_archetypes()
ARCHETYPE_MAP: dict[str, SimulatedStudentArchetype] = {s.id: s for s in STUDENT_ARCHETYPES}


def _load_custom_archetypes() -> None:
    if not CUSTOM_STUDENTS_PATH.exists():
        return
    try:
        items = json.loads(CUSTOM_STUDENTS_PATH.read_text(encoding="utf-8"))
        for raw in items:
            arch = SimulatedStudentArchetype.model_validate(raw)
            if arch.id not in ARCHETYPE_MAP:
                STUDENT_ARCHETYPES.append(arch)
                ARCHETYPE_MAP[arch.id] = arch
    except Exception:
        pass


def _save_custom_archetypes() -> None:
    builtin_ids = {"stu_lim_chain", "stu_app_int", "stu_concept_gap", "stu_advanced", "stu_multivar_series"}
    custom = [s.model_dump() for s in STUDENT_ARCHETYPES if s.id not in builtin_ids]
    CUSTOM_STUDENTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    CUSTOM_STUDENTS_PATH.write_text(json.dumps(custom, ensure_ascii=False, indent=2), encoding="utf-8")


def add_custom_archetype(
    *,
    name: str,
    tagline: str,
    background: str,
    learning_style: str,
    learning_rate: float,
    mastery: dict[str, float],
    misconceptions: dict[str, float],
    opening_topics: list[str],
    persona_note: str = "",
) -> SimulatedStudentArchetype:
    sid = f"stu_custom_{uuid.uuid4().hex[:6]}"
    arch = SimulatedStudentArchetype(
        id=sid,
        name=name.strip() or "自定义模拟学生",
        tagline=tagline.strip() or "用户自定义认知画像的模拟学生。",
        background=background.strip() or "一元微积分学习者。",
        learning_style=learning_style.strip() or "需要针对性引导与反例纠偏。",
        opening_topics=[t.strip() for t in opening_topics if t.strip()]
        or ["老师，我在做一元微积分题时经常搞混前提条件，能帮我梳理一下吗？"],
        initial_state=TrueStudentState(
            turn=0,
            mastery={k: round(max(0.05, min(0.98, float(v))), 3) for k, v in mastery.items()},
            misconceptions={k: round(max(0.05, min(0.98, float(v))), 3) for k, v in misconceptions.items() if float(v) > 0},
            learning_rate=round(max(0.08, min(0.50, float(learning_rate))), 3),
            persona_note=persona_note.strip() or tagline.strip(),
        ),
    )
    STUDENT_ARCHETYPES.append(arch)
    ARCHETYPE_MAP[arch.id] = arch
    _save_custom_archetypes()
    return arch


def _ensure_full_mastery(arch: SimulatedStudentArchetype) -> SimulatedStudentArchetype:
    """Backfill any newly expanded full-calculus KCs smoothly based on the student's baseline."""
    vals = list(arch.initial_state.mastery.values())
    base = round(max(0.20, min(0.85, (sum(vals) / len(vals)) * 0.88)), 2) if vals else 0.45
    for kc in KCS:
        arch.initial_state.mastery.setdefault(kc.id, base)
    return arch


_load_custom_archetypes()
for _a in STUDENT_ARCHETYPES:
    _ensure_full_mastery(_a)


def get_archetype(archetype_id: str) -> SimulatedStudentArchetype:
    return _ensure_full_mastery(ARCHETYPE_MAP.get(archetype_id, STUDENT_ARCHETYPES[0]))
