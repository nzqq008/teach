from __future__ import annotations

import asyncio
import io
import json
import math
import re
import uuid
from collections import Counter
from pathlib import Path
from typing import Iterable

from pypdf import PdfReader

from app.curriculum.models import MaterialSection, TeachingMaterial

CUSTOM_MATERIALS_PATH = Path(__file__).resolve().parents[2] / "data" / "custom_materials.json"
TONGJI_CASES_PATH = Path(__file__).resolve().parents[2] / "courses" / "tongji_structured_cases.json"

KC_TAG_RULES: list[tuple[str, list[str]]] = [
    ("limit_concept", ["左右极限", "去心邻域", "函数值", "ε-δ", "极限定义"]),
    ("limit_computation", ["极限四则", "重要极限", "sinx/x", "1+1/x", "极限计算"]),
    ("infinitesimal_equiv", ["等价无穷小", "高阶无穷小", "o(x", "tan x - sin x", "加减抵消"]),
    ("continuity_ivp", ["连续", "间断点", "介值定理", "零点存在"]),
    ("derivative_def", ["导数定义", "可导必连续", "差商", "|x|", "尖点"]),
    ("chain_product_rule", ["链式法则", "内层导数", "乘积求导", "复合函数", "sin(x"]),
    ("implicit_parametric", ["隐函数", "参数方程", "幂指函数", "x^x", "对数求导"]),
    ("differential_approx", ["微分", "dy", "Δy", "线性主部", "近似"]),
    ("mvt_rolle_lagrange", ["中值定理", "罗尔", "拉格朗日", "柯西"]),
    ("lhopital_rule", ["洛必达", "未定式", "0/0", "∞/∞"]),
    ("monotonicity_extrema", ["极值", "驻点", "单调", "闭区间最值", "端点"]),
    ("concavity_taylor", ["拐点", "凹凸", "二阶导", "泰勒", "x^3"]),
    ("antiderivative_basic", ["原函数", "不定积分", "+c", "常数 c", "乘积积分"]),
    ("substitution_method", ["换元", "凑微分", "换上下限", "du"]),
    ("integration_by_parts", ["分部积分", "反对幂指三", "udv"]),
    ("ftc_definite_integral", ["变上限", "牛顿", "莱布尼茨", "微积分基本定理"]),
    ("ode_separable_linear", ["可分离变量", "一阶线性", "微分方程", "积分因子", "齐次方程"]),
    ("ode_second_const", ["二阶常系数", "特征方程", "重根", "共轭复根", "待定系数"]),
    ("ode_modeling", ["初值问题", "微分方程建模", "通解", "特解"]),
    ("multi_limit_cont", ["多元极限", "二元函数", "路径", "y=kx", "多元连续"]),
    ("multi_partial_diff", ["偏导", "全微分", "可微", "切平面", "dz="]),
    ("multi_chain_implicit", ["多元复合", "隐函数求导", "树状", "雅可比"]),
    ("multi_extrema_lagrange", ["多元极值", "条件极值", "拉格朗日乘数", "hessian", "ac-b^2"]),
    ("double_integral_rect", ["二重积分", "累次积分", "交换积分次序", "x-型", "y-型"]),
    ("double_integral_polar", ["极坐标", "雅可比因子", "r dr", "圆域", "扇形域"]),
    ("triple_integral", ["三重积分", "柱面坐标", "球面坐标", "投影法", "截面法"]),
    ("line_integral_green", ["曲线积分", "格林公式", "路径无关", "单连通", "奇点"]),
    ("surface_integral_gauss", ["曲面积分", "高斯公式", "散度定理", "封闭曲面", "补面"]),
    ("stokes_vector_field", ["斯托克斯", "旋度", "梯度", "散度", "方向导数"]),
    ("series_convergence", ["常数项级数", "正项级数", "调和级数", "比值审敛", "比较审敛", "通项趋零"]),
    ("series_abs_cond", ["交错级数", "莱布尼茨", "绝对收敛", "条件收敛", "重排"]),
    ("power_fourier_series", ["幂级数", "收敛半径", "收敛域", "傅里叶级数", "端点敛散"]),
]

MISC_TAG_RULES: list[tuple[str, list[str]]] = [
    ("M03_equiv_infinitesimal_in_sum", ["加减", "tan x - sin x", "高阶余项", "等价无穷小"]),
    ("M07_chain_rule_drop_inner", ["漏乘", "内层导数", "链式法则", "复合函数"]),
    ("M08_product_rule_multiply_derivs", ["乘积求导", "f'g'"]),
    ("M09_power_exp_misuse", ["幂指", "x^x", "对数求导"]),
    ("M13_lhopital_non_indeterminate", ["未定式", "洛必达", "0/0", "∞/∞"]),
    ("M15_stationary_is_extremum", ["驻点", "极值", "x^3", "变号"]),
    ("M16_extrema_miss_endpoints", ["端点", "闭区间最值"]),
    ("M17_inflection_second_zero", ["拐点", "二阶导", "x^4", "凹凸"]),
    ("M19_integral_split_product", ["乘积积分", "积分的乘积", "拆成"]),
    ("M21_sub_forget_du_factor", ["凑微分", "du", "换元"]),
    ("M22_def_integral_no_bound_change", ["换上下限", "换限"]),
    ("M23_ibp_sign_or_u_choice", ["分部积分", "反对幂指三"]),
    ("M24_ftc_var_limit_drop_chain", ["变上限", "上限求导", "乘以上限导数"]),
    ("M25_ode_drop_singular_solution", ["分离变量", "漏解", "y=0"]),
    ("M26_ode_repeated_root_no_x", ["重根", "特征方程", "乘 x"]),
    ("M27_multi_limit_two_paths_only", ["坐标轴", "路径", "xy/(x^2+y^2)"]),
    ("M28_partial_exists_implies_diff", ["偏导存在", "不连续", "不可微"]),
    ("M29_multi_chain_miss_branch", ["多元复合", "漏分支", "依赖树"]),
    ("M30_double_swap_order_wrong_bounds", ["交换积分次序", "画图", "区域草图"]),
    ("M31_polar_forget_jacobian_r", ["极坐标", "雅可比", "漏 r", "r dr"]),
    ("M32_green_ignore_singularity", ["格林公式", "奇点", "挖洞", "2π"]),
    ("M33_gauss_open_surface_no_cap", ["高斯公式", "补面", "封闭曲面", "外侧"]),
    ("M34_series_nth_term_zero_converges", ["调和级数", "通项趋", "必要条件"]),
    ("M35_cond_conv_rearrange_or_abs", ["条件收敛", "绝对收敛", "重排", "莱布尼茨"]),
    ("M36_power_series_miss_endpoints", ["收敛域", "收敛半径", "端点"]),
]


def _tag_kcs(text: str) -> list[str]:
    low = text.lower()
    return [kc for kc, kws in KC_TAG_RULES if any(k.lower() in low for k in kws)][:4]


def _tag_misconceptions(text: str) -> list[str]:
    low = text.lower()
    return [mid for mid, kws in MISC_TAG_RULES if any(k.lower() in low for k in kws)][:4]


def _classify_case_type(text: str, style: str = "") -> str:
    low = text.lower()
    if any(k in low for k in ["反例", "陷阱", "误区", "不能直接", "漏乘", "切忌", "易错", "并非"]):
        return "counterexample"
    if any(k in low for k in ["例", "计算", "求解", "解：", "例如", "x^3", "tan x", "sin("]):
        return "worked_example"
    if any(k in low for k in ["定理", "定义", "充分", "必要", "前提", "法则", "公式"]):
        return "theorem_anchor"
    if any(k in low for k in ["直觉", "几何", "图像", "类比", "想象", "速度", "斜率"]) or "直觉" in style:
        return "intuition"
    return "general"


def _extract_tokens(text: str) -> list[str]:
    """Tokenize math formulas, English terms, and Chinese bi-grams/words for BM25."""
    low = text.lower()
    raw = re.findall(r"[a-zA-Z_][a-zA-Z0-9_']*|[0-9]+|[\u4e00-\u9fff]+", low)
    tokens: list[str] = []
    for tok in raw:
        if re.match(r"^[\u4e00-\u9fff]+$", tok):
            if len(tok) <= 2:
                tokens.append(tok)
            else:
                tokens.extend(tok[i : i + 2] for i in range(len(tok) - 1))
        elif len(tok) >= 1:
            tokens.append(tok)
    return tokens


class _BM25Index:
    """Zero-dependency fast BM25 index supporting full 600+ page calculus textbooks."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.n = len(docs)
        self.doc_tfs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        df: Counter[str] = Counter()
        for doc in docs:
            toks = _extract_tokens(doc)
            tf = Counter(toks)
            self.doc_tfs.append(tf)
            self.doc_lens.append(len(toks))
            for t in tf:
                df[t] += 1
        self.avgdl = (sum(self.doc_lens) / self.n) if self.n else 1.0
        self.idf = {t: math.log(1.0 + (self.n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def score_all(self, query: str) -> list[float]:
        q_toks = _extract_tokens(query)
        if not q_toks or self.n == 0:
            return [0.0] * self.n
        scores = [0.0] * self.n
        for i in range(self.n):
            tf = self.doc_tfs[i]
            dl = self.doc_lens[i]
            denom_base = self.k1 * (1.0 - self.b + self.b * dl / max(1.0, self.avgdl))
            s = 0.0
            for qt in q_toks:
                f = tf.get(qt, 0)
                if f:
                    s += self.idf.get(qt, 0.0) * (f * (self.k1 + 1.0)) / (f + denom_base)
            scores[i] = s
        return scores


def _builtin_materials() -> list[TeachingMaterial]:
    return [
        TeachingMaterial(
            id="mat_rigorous",
            name="材料A：严谨定义与定理推导讲义",
            style="严谨推导型",
            description="以 ε-δ 严格定义、定理充分必要条件与完整代数推导为核心，适合夯实证明逻辑与边界前提。",
            pedagogical_focus="先核对定理前提与定义结构，再严格分步推导，最后检验充分性与必要性。",
            sections=[
                MaterialSection(
                    id="rig_limit", title="极限定义与等价无穷小严格阶数",
                    kc_ids=["limit_concept", "limit_computation", "infinitesimal_equiv", "continuity_ivp"],
                    content=(
                        "函数极限仅刻画去心邻域内的趋势，与该点函数值无关。四则运算法则要求各分项极限分别存在。"
                        "等价无穷小仅在乘除因子中可直接替换；遇加减抵消项（如 tan x - sin x）必须先提取公因式或保留泰勒高阶余项 o(x^n)。"
                    ),
                ),
                MaterialSection(
                    id="rig_deriv", title="导数定义、链式与对数求导法则",
                    kc_ids=["derivative_def", "chain_product_rule", "implicit_parametric", "differential_approx"],
                    content=(
                        "使用差商定义 f'(x0)=lim[f(x0+h)-f(x0)]/h 时必须严格对齐分子增量与分母步长。"
                        "可导必连续，但连续未必可导。复合函数求导必须逐层乘以内层导数；隐函数求导需将 y 视为 y(x) 附带 y'；"
                        "幂指函数 u(x)^v(x) 统一改写为 exp(v ln u) 后求导。"
                    ),
                ),
                MaterialSection(
                    id="rig_app", title="中值定理前提、洛必达与极值判别",
                    kc_ids=["mvt_rolle_lagrange", "lhopital_rule", "monotonicity_extrema", "concavity_taylor"],
                    content=(
                        "拉格朗日中值定理必须逐项核验“闭区间连续、开区间可导”。洛必达法则严格限定 0/0 或 ∞/∞ 未定式，"
                        "每次使用前须先代入判型，且分子分母各自求导而非套用商的求导法则。"
                        "驻点 f'(x0)=0 仅为必要条件，须结合左右变号判断极值，闭区间最值必比较端点值。"
                    ),
                ),
                MaterialSection(
                    id="rig_int", title="原函数族、换元换限与变上限求导",
                    kc_ids=["antiderivative_basic", "substitution_method", "integration_by_parts", "ftc_definite_integral"],
                    content=(
                        "不定积分结果是原函数族 F(x)+C，积分对乘积不具可拆性。换元时必须同步替换微分 dx=g'(u)du，"
                        "定积分换元须同步更新上下限。分部积分 ∫u dv = uv - ∫v du 遵循“反对幂指三”选 u。"
                        "变上限积分 d/dx ∫_a^{g(x)} f(t)dt = f(g(x))g'(x) 需完整乘以上限导数。"
                    ),
                ),
                MaterialSection(
                    id="rig_ode", title="常微分方程通解结构与特征根重数",
                    kc_ids=["ode_separable_linear", "ode_second_const", "ode_modeling"],
                    content=(
                        "分离变量法除以 g(y) 前必须单独检验 g(y)=0 是否为奇解（如 y'=y^2 不可漏解 y=0）。"
                        "二阶常系数齐次方程特征根为二重实根 r 时，线性无关解组为 e^{rx} 与 x e^{rx}；"
                        "非齐次特解若与特征根重合 k 次，必须乘以 x^k 升次。"
                    ),
                ),
                MaterialSection(
                    id="rig_multi_diff", title="多元极限路径、全微分与复合链式法则",
                    kc_ids=["multi_limit_cont", "multi_partial_diff", "multi_chain_implicit", "multi_extrema_lagrange"],
                    content=(
                        "二元极限要求沿平面任意路径趋近均相等，不可仅验坐标轴。"
                        "偏导数存在既不保证连续也不保证可微；一阶偏导连续是可微的充分条件。"
                        "多元复合求偏导须按变量依赖树将所有路径贡献相加；条件极值构造拉格朗日函数并核验边界。"
                    ),
                ),
                MaterialSection(
                    id="rig_multi_int", title="重积分次序交换与雅可比行列式变换",
                    kc_ids=["double_integral_rect", "double_integral_polar", "triple_integral"],
                    content=(
                        "交换二次积分次序必须先画出积分区域草图再重读上下边界，严禁直接互换原上下限。"
                        "极坐标换元面积微元必须乘以雅可比因子 r（dxdy=r dr dθ）；球面坐标体积微元为 r^2 sinφ dr dφ dθ。"
                    ),
                ),
                MaterialSection(
                    id="rig_vector", title="格林公式、高斯散度定理与斯托克斯公式前提",
                    kc_ids=["line_integral_green", "surface_integral_gauss", "stokes_vector_field"],
                    content=(
                        "格林公式要求区域单连通且偏导处处连续，若含奇点（如原点）必须挖去小圆并补反向内边界。"
                        "高斯公式严格要求封闭曲面取外侧；开口曲面必须先补面构成封闭曲面，再减去补面上的曲面积分。"
                    ),
                ),
                MaterialSection(
                    id="rig_series", title="级数敛散审敛法与幂级数收敛域端点检验",
                    kc_ids=["series_convergence", "series_abs_cond", "power_fourier_series"],
                    content=(
                        "通项趋于 0 仅为级数收敛必要条件（调和级数 ∑1/n 发散）。交错级数须核验莱布尼茨单调递减与趋零条件，"
                        "严格区分绝对收敛与条件收敛（条件收敛重排可改和）。幂级数求出收敛半径 R 后必须单独代入两端点判敛散。"
                    ),
                ),
            ],
        ),
        TeachingMaterial(
            id="mat_intuition",
            name="材料B：几何直觉与反例辨析讲义",
            style="直觉反例型",
            description="通过图像几何意义、物理类比和经典反例（|x|、x^3、x^4、tan x - sin x）精准击破常见误解。",
            pedagogical_focus="先用几何画面建立直觉，再抛出经典反例暴露学生的隐蔽误区，最后提炼防踩坑口诀。",
            sections=[
                MaterialSection(
                    id="int_limit", title="图像视角看极限与“加减相消”陷阱",
                    kc_ids=["limit_concept", "limit_computation", "infinitesimal_equiv", "continuity_ivp"],
                    content=(
                        "把极限想象成“沿着曲线无限逼近但不踩进洞里”：把点挖掉抬高不影响左右逼近高度。"
                        "反例警示：tan x - sin x 若直接把两项都换成 x 会相减得 0，实质是丢掉了 x^3/2 这一主导项！"
                    ),
                ),
                MaterialSection(
                    id="int_deriv", title="尖点反例与“剥洋葱”链式法则",
                    kc_ids=["derivative_def", "chain_product_rule", "implicit_parametric", "differential_approx"],
                    content=(
                        "典型反例 y=|x| 在原点不断裂却有尖角，左右切线斜率分别是 -1 和 +1，说明连续不保证可导。"
                        "复合函数就像剥洋葱，剥一层乘一个内层导数；微分 dy 则是沿着切线走出的高度，与真实曲线增量 Δy 相差高阶弯曲项。"
                    ),
                ),
                MaterialSection(
                    id="int_app", title="经典反例库：x^3 驻点、x^4 拐点与非未定式洛必达",
                    kc_ids=["mvt_rolle_lagrange", "lhopital_rule", "monotonicity_extrema", "concavity_taylor"],
                    content=(
                        "三大高频翻车反例：① y=x^3 在 0 处平了一下但继续上升，不是极值；"
                        "② y=x^4 在 0 处二阶导为 0 但两边都向上弯，不是拐点；"
                        "③ lim(x->1)(x^2+1)/(x+1) 直接代入就是 2/2=1，强用洛必达反而算出 2！"
                    ),
                ),
                MaterialSection(
                    id="int_int", title="面积累积直觉与积分防错口诀",
                    kc_ids=["antiderivative_basic", "substitution_method", "integration_by_parts", "ftc_definite_integral"],
                    content=(
                        "积分是微元面积的累加，不能把两个函数的乘积面积拆成面积之积。"
                        "防错口诀：换元必写 du、定积分换元必换限、分部积分别忘减号、变上限求导像链式法则一样乘上限导数。"
                    ),
                ),
                MaterialSection(
                    id="int_ode", title="微分方程斜率场直觉与重根升次反例",
                    kc_ids=["ode_separable_linear", "ode_second_const", "ode_modeling"],
                    content=(
                        "把一阶微分方程想象成平面上的“水流方向场”。反例警示：解 y''-2y'+y=0 若重根写成 (C1+C2)e^x，"
                        "两个常数其实合并成了一个 C，丢掉了第二个线性无关解 x e^x！分离变量除以 y 时别忘检查平衡线 y=0。"
                    ),
                ),
                MaterialSection(
                    id="int_multi_diff", title="多元曲面直觉：xy/(x^2+y^2) 经典反例与依赖树",
                    kc_ids=["multi_limit_cont", "multi_partial_diff", "multi_chain_implicit", "multi_extrema_lagrange"],
                    content=(
                        "反例警示：f(x,y)=xy/(x^2+y^2) 沿两条坐标轴看像平地（偏导存在且为0），但沿 y=x 对角线逼近高度一直是 1/2！"
                        "这直观说明：只有东西南北两条线平不代表曲面在原点连续或有切平面。多元复合求导务必先画树状依赖图防漏分支。"
                    ),
                ),
                MaterialSection(
                    id="int_multi_int", title="重积分画图穿线法与扇形微元 r·dθ·dr",
                    kc_ids=["double_integral_rect", "double_integral_polar", "triple_integral"],
                    content=(
                        "交换二重积分次序的铁律是“先画区域图，再换方向穿针”：比如 0≤x≤y≤1 是上半三角形，先穿 x 必为 0 到 y。"
                        "极坐标千万别漏乘 r：越远离圆心扇形弧长 r·dθ 越宽，所以小格子面积一定是 r dr dθ。"
                    ),
                ),
                MaterialSection(
                    id="int_vector", title="格林奇点“挖洞”与高斯公式“加盖子”反例",
                    kc_ids=["line_integral_green", "surface_integral_gauss", "stokes_vector_field"],
                    content=(
                        "经典奇点反例：绕原点的 ∮(-y dx+x dy)/(x^2+y^2) 看似 ∂Q/∂x-∂P/∂y=0，但原点像一根插破曲面的针，直接套格林公式得 0 就错了，真实值是 2π！"
                        "高斯公式则像算封闭水箱总流出水量：敞口碗不是封闭曲面，必须先“加个盖子”用高斯，再减去盖子流出的那一份。"
                    ),
                ),
                MaterialSection(
                    id="int_series", title="调和级数发散直觉与幂级数“查两头”口诀",
                    kc_ids=["series_convergence", "series_abs_cond", "power_fourier_series"],
                    content=(
                        "反例警示：调和级数 ∑1/n 每一项虽然越来越小趋于 0，但按 2 的幂次分组每组和都大于 1/2，累加起来照样冲向无穷大！"
                        "求幂级数收敛域记住口诀“算出半径 R，必查左右两头端点”：比如 ∑x^n/n 在 x=-1 收敛、x=1 发散，收敛域是 [-1, 1)。"
                    ),
                ),
            ],
        ),
        TeachingMaterial(
            id="mat_concise",
            name="材料C：精炼考点与速通例题讲义",
            style="考点速通型",
            description="高度浓缩公式表与高频考题套路，节奏快但较少展开反例与底层原理证明。",
            pedagogical_focus="直接给出核心公式与解题步骤模板，快速刷过典型计算题。",
            sections=[
                MaterialSection(
                    id="con_all", title="一元微积分核心公式与速通要点",
                    kc_ids=[
                        "limit_concept", "limit_computation", "infinitesimal_equiv", "continuity_ivp",
                        "derivative_def", "chain_product_rule", "implicit_parametric", "differential_approx",
                        "mvt_rolle_lagrange", "lhopital_rule", "monotonicity_extrema", "concavity_taylor",
                        "antiderivative_basic", "substitution_method", "integration_by_parts", "ftc_definite_integral",
                    ],
                    content=(
                        "速记要点：1) 极限优先代入，0/0 型可用洛必达或等价无穷小；2) 求导牢记乘积法则与链式法则；"
                        "3) 极值先求驻点再看单调性，最值比较端点；4) 积分常用凑微分与分部积分 ∫u dv = uv - ∫v du。"
                    ),
                ),
            ],
        ),
    ]


def _load_tongji_structured_material() -> TeachingMaterial | None:
    if not TONGJI_CASES_PATH.exists():
        return None
    try:
        raw = json.loads(TONGJI_CASES_PATH.read_text(encoding="utf-8"))
        sections = [MaterialSection.model_validate(item) for item in raw]
        if not sections:
            return None
        return TeachingMaterial(
            id="mat_tongji_structured",
            name="旗舰教材：同济高等数学（上下册）全考点名师教学示范库",
            style="名师示范型",
            description="覆盖同济高数上下册全部 55 个细粒度知识点，每考点挂载核心定理/分步典例与反例避坑教学示范。",
            pedagogical_focus="严格参照挂载在目标知识点与活跃误区上的真实名师教学示范，因材施教、讲清本质并引导动手思考。",
            sections=sections,
        )
    except Exception:
        return None


class TeachingMaterialStore:
    def __init__(self) -> None:
        self._materials: dict[str, TeachingMaterial] = {}
        self._bm25_cache: dict[str, _BM25Index] = {}
        tongji_mat = _load_tongji_structured_material()
        if tongji_mat is not None:
            self._enrich_material(tongji_mat)
            self._materials[tongji_mat.id] = tongji_mat
        for mat in _builtin_materials():
            self._enrich_material(mat)
            self._materials[mat.id] = mat
        self._load_custom_materials()

    def _get_bm25(self, mat: TeachingMaterial) -> _BM25Index:
        idx = self._bm25_cache.get(mat.id)
        if idx is None or idx.n != len(mat.sections):
            idx = _BM25Index([f"{s.title}\n{s.content}" for s in mat.sections])
            self._bm25_cache[mat.id] = idx
        return idx

    def _enrich_material(self, mat: TeachingMaterial) -> None:
        for i, sec in enumerate(mat.sections):
            if not sec.source_anchor:
                sec.source_anchor = f"§{i + 1}"
            if not sec.kc_ids:
                sec.kc_ids = _tag_kcs(f"{sec.title} {sec.content}")
            if not sec.misconception_ids:
                sec.misconception_ids = _tag_misconceptions(f"{sec.title} {sec.content}")
            if sec.case_type == "general":
                sec.case_type = _classify_case_type(f"{sec.title} {sec.content}", mat.style)  # type: ignore[assignment]

    def _load_custom_materials(self) -> None:
        if not CUSTOM_MATERIALS_PATH.exists():
            return
        try:
            raw_list = json.loads(CUSTOM_MATERIALS_PATH.read_text(encoding="utf-8"))
            for raw in raw_list:
                mat = TeachingMaterial.model_validate(raw)
                self._enrich_material(mat)
                self._materials[mat.id] = mat
        except Exception:
            pass

    def _save_custom_materials(self) -> None:
        try:
            CUSTOM_MATERIALS_PATH.parent.mkdir(parents=True, exist_ok=True)
            customs = [m.model_dump() for m in self._materials.values() if m.is_custom]
            CUSTOM_MATERIALS_PATH.write_text(json.dumps(customs, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    def list_materials(self) -> list[TeachingMaterial]:
        return list(self._materials.values())

    def get(self, material_id: str) -> TeachingMaterial:
        if material_id not in self._materials:
            return next(iter(self._materials.values()))
        return self._materials[material_id]

    def retrieve_context(self, material_id: str, kc_ids: Iterable[str]) -> list[MaterialSection]:
        mat = self.get(material_id)
        target = set(kc_ids)
        matched = [s for s in mat.sections if not target or (set(s.kc_ids) & target)]
        return matched[:3] if matched else mat.sections[:2]

    def retrieve_for_diagnosis(
        self,
        material_id: str,
        *,
        target_kcs: Iterable[str],
        active_misconception_ids: Iterable[str] = (),
        weak_prereq_kcs: Iterable[str] = (),
        exclude_anchors: Iterable[str] = (),
        zpd_level: str = "mid",
        query_text: str = "",
        top_k: int = 3,
    ) -> list[MaterialSection]:
        """Diagnosis-guided pedagogical exemplar retrieval (primary-KC & misconception grounded + session dedup)."""
        mat = self.get(material_id)
        if not mat.sections:
            return []
        t_kcs = set(target_kcs)
        a_miscs = set(active_misconception_ids)
        w_prereqs = set(weak_prereq_kcs)
        used_anchors = set(exclude_anchors)
        bm25_scores = self._get_bm25(mat).score_all(query_text) if query_text else [0.0] * len(mat.sections)
        max_bm25 = max(bm25_scores) if bm25_scores else 0.0

        zpd_pref = {
            "low": {"theorem_anchor", "intuition", "worked_example"},
            "mid": {"worked_example", "counterexample", "theorem_anchor"},
            "high": {"counterexample", "theorem_anchor"},
        }.get(zpd_level, {"worked_example", "counterexample"})

        scored: list[tuple[float, int, MaterialSection]] = []
        for idx, sec in enumerate(mat.sections):
            score = 0.0
            # Channel 1: Full-text BM25 normalized score (0..3.0)
            if max_bm25 > 0.0 and bm25_scores[idx] > 0.0:
                score += 3.0 * (bm25_scores[idx] / max_bm25)
            # Channel 2: Cognitive-diagnosis exemplar reranking
            if a_miscs and (set(sec.misconception_ids) & a_miscs):
                score += 5.5
                if sec.case_type == "counterexample":
                    score += 1.8
            if sec.kc_ids and sec.kc_ids[0] in t_kcs:
                score += 4.2
            kc_hits = len(set(sec.kc_ids) & t_kcs)
            if kc_hits:
                score += 2.2 * kc_hits
            if w_prereqs and (set(sec.kc_ids) & w_prereqs):
                score += 2.6
                if sec.case_type in {"theorem_anchor", "intuition"}:
                    score += 0.8
            if sec.case_type in zpd_pref:
                score += 1.2
            if sec.source_anchor and sec.source_anchor in used_anchors:
                score -= 2.8  # Encourage fresh exemplars within the same lesson
            scored.append((score, -idx, sec))

        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        picked = [sec for sc, _, sec in scored if sc > 0][:top_k]
        return picked if picked else mat.sections[: min(top_k, len(mat.sections))]

    def _build_sections_from_pages(
        self, mat_id: str, style: str, pages: list[tuple[str, str]]
    ) -> list[MaterialSection]:
        sections: list[MaterialSection] = []
        for anchor, page_text in pages:
            paras = [p.strip() for p in re.split(r"\n{2,}", page_text) if p.strip()]
            buf = ""
            part_idx = 0
            for para in paras:
                if buf and len(buf) + len(para) > 850:
                    part_idx += 1
                    sec_anchor = f"{anchor}" if part_idx == 1 else f"{anchor}-{part_idx}"
                    first_line = buf.splitlines()[0][:36].strip("# ")
                    sections.append(
                        MaterialSection(
                            id=f"{mat_id}_s{len(sections) + 1}",
                            title=first_line or f"教案案例 {len(sections) + 1}",
                            kc_ids=_tag_kcs(buf),
                            misconception_ids=_tag_misconceptions(buf),
                            case_type=_classify_case_type(buf, style),  # type: ignore[arg-type]
                            source_anchor=sec_anchor,
                            content=buf[:1100],
                        )
                    )
                    buf = para
                    if len(sections) >= 1200:
                        return sections
                else:
                    buf = f"{buf}\n{para}".strip() if buf else para
            if buf and len(sections) < 1200:
                part_idx += 1
                sec_anchor = f"{anchor}" if part_idx == 1 else f"{anchor}-{part_idx}"
                first_line = buf.splitlines()[0][:36].strip("# ")
                sections.append(
                    MaterialSection(
                        id=f"{mat_id}_s{len(sections) + 1}",
                        title=first_line or f"教案案例 {len(sections) + 1}",
                        kc_ids=_tag_kcs(buf),
                        misconception_ids=_tag_misconceptions(buf),
                        case_type=_classify_case_type(buf, style),  # type: ignore[arg-type]
                        source_anchor=sec_anchor,
                        content=buf[:1100],
                    )
                )
        return sections

    def add_custom(
        self,
        name: str,
        style: str,
        description: str,
        content: str,
        *,
        pages: list[tuple[str, str]] | None = None,
    ) -> TeachingMaterial:
        mat_id = f"mat_custom_{uuid.uuid4().hex[:6]}"
        clean_style = style.strip() or "自定义教案"
        if pages is None:
            raw_chunks = [c.strip() for c in re.split(r"\n{2,}", content) if c.strip()] or [content.strip()]
            pages = [(f"§{i + 1}", chunk) for i, chunk in enumerate(raw_chunks[:1200])]
        sections = self._build_sections_from_pages(mat_id, clean_style, pages)
        mat = TeachingMaterial(
            id=mat_id,
            name=name.strip() or "自定义微积分教案",
            style=clean_style,
            description=description.strip() or f"用户上传的自定义微积分教学材料（全量编译 {len(sections)} 个教学案例单元）。",
            pedagogical_focus="严格依据教师上传的真实教案案例与出处锚点组织讲解与反例纠偏。",
            sections=sections,
            is_custom=True,
        )
        self._materials[mat.id] = mat
        self._bm25_cache.pop(mat.id, None)
        self._save_custom_materials()
        return mat

    def add_uploaded_file(self, filename: str, raw_bytes: bytes, style: str = "自定义教案") -> TeachingMaterial:
        if filename.lower().endswith(".pdf"):
            reader = PdfReader(io.BytesIO(raw_bytes))
            pages: list[tuple[str, str]] = []
            for idx, page in enumerate(reader.pages):
                txt = (page.extract_text() or "").strip()
                if txt:
                    pages.append((f"p.{idx + 1}", txt))
            if not pages:
                pages = [("p.1", "（空文档）")]
            return self.add_custom(
                name=filename.rsplit(".", 1)[0],
                style=style,
                description=f"从 PDF 文件 {filename} 全量解析的教学案例库（{len(pages)} 页）",
                content="",
                pages=pages,
            )
        text = raw_bytes.decode("utf-8", errors="ignore").strip() or "（空文档）"
        return self.add_custom(
            name=filename.rsplit(".", 1)[0],
            style=style,
            description=f"从文件 {filename} 导入的教学案例库",
            content=text,
        )

    async def compile_with_llm(self, material_id: str, ontology: Any, llm: Any) -> TeachingMaterial:
        """Offline one-time pedagogical case compiler: distills raw textbook chunks into structured cases & caches."""
        mat = self.get(material_id)
        if not mat.sections or llm.is_mock:
            self._enrich_material(mat)
            return mat

        kc_ids_valid = {k.id for k in ontology.kcs}
        misc_ids_valid = {m.id for m in ontology.misconceptions}
        kc_hint = ", ".join(f"{k.id}({k.name})" for k in ontology.kcs)
        misc_hint = ", ".join(f"{m.id}({m.name})" for m in ontology.misconceptions)

        batch_size = 4
        batches = [mat.sections[i : i + batch_size] for i in range(0, min(len(mat.sections), 48), batch_size)]
        sem = asyncio.Semaphore(3)

        async def _compile_batch(batch: list[MaterialSection]) -> None:
            raw_txt = "\n\n".join(
                f"ID={s.id} | 出处={s.source_anchor} | 原文={s.content[:650]}" for s in batch
            )
            prompt = (
                "你是微积分教材离线编译器。请把下面若干教材原文片段分别提炼为【精炼、忠实原文的声明式教学案例】"
                "（保留核心定理前提、经典例题或反例要点，严禁编造原文没有的内容），并精准绑定知识点与误解 ID。\n"
                "【严格输出JSON】：\n"
                '{"items":[{"id":"原ID","title":"12字内精炼标题","case_type":"theorem_anchor|worked_example|counterexample|intuition|general",'
                '"kc_ids":["..."],"misconception_ids":["..."],"distilled_content":"120-260字忠实原文的教学案例要点"}]}\n\n'
                f"可用 kc_id：{kc_hint}\n可用 misconception_id：{misc_hint}\n\n【原文片段】\n{raw_txt}"
            )
            async with sem:
                try:
                    data, _ = await llm.complete_json(
                        [{"role": "system", "content": "输出合法 JSON，严格忠实教材原文。"}, {"role": "user", "content": prompt}],
                        temperature=0.1,
                        max_tokens=1600,
                        purpose="material_compile",
                    )
                except Exception:
                    return
            sec_map = {s.id: s for s in batch}
            for item in data.get("items") or []:
                sec = sec_map.get(str(item.get("id") or ""))
                if not sec:
                    continue
                if item.get("title"):
                    sec.title = str(item["title"]).strip()[:40]
                ct = str(item.get("case_type") or "")
                if ct in {"theorem_anchor", "worked_example", "counterexample", "intuition", "general"}:
                    sec.case_type = ct  # type: ignore[assignment]
                valid_k = [k for k in (item.get("kc_ids") or []) if k in kc_ids_valid]
                if valid_k:
                    sec.kc_ids = valid_k[:4]
                valid_m = [m for m in (item.get("misconception_ids") or []) if m in misc_ids_valid]
                if valid_m:
                    sec.misconception_ids = valid_m[:4]
                if item.get("distilled_content"):
                    sec.content = str(item["distilled_content"]).strip()[:900]

        await asyncio.gather(*(_compile_batch(b) for b in batches))
        self._enrich_material(mat)
        self._bm25_cache.pop(mat.id, None)
        if mat.is_custom:
            self._save_custom_materials()
        return mat


material_store = TeachingMaterialStore()
