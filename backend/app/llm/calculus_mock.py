from __future__ import annotations

import json
import re


# Each offline example pairs an explanation with a smaller step for follow-up questions.
_OFFLINE_LESSONS = (
    (("洛必达", "洛必塔", "lhopital"),
     "用洛必达法则前先分别求分子、分母的极限。以 $(x^2+1)/(x+1)$ 在 $x=1$ 处为例，两者都趋于 2，所以直接相除得 1。只有遇到零比零或无穷比无穷型，才继续检查求导等适用条件。",
     "先遮住分母，只算分子：把 1 代入 $x^2+1$ 得多少？再对分母 $x+1$ 做一次。分母的极限非零时，可以直接取商的极限。"),
    (("调和级数", "harmonic series"),
     "调和级数的通项趋于零，但部分和仍会不断增长。把第 3、4 项放一组，第 5 到 8 项放一组，以后每组项数翻倍。每组至少贡献 $1/2$，这样的组有无穷多个，所以级数发散。",
     "先只看第 5 到 8 项。每一项都至少是 $1/8$，四项加起来至少是多少？下一组有八项，每项至少是 $1/16$。"),
    (("极坐标", "雅可比"),
     "换成极坐标后，一小块区域近似为扇环。径向宽度是 $dr$，沿圆周的长度约为 $r\\,d\\theta$，所以面积元是 $r\\,dr\\,d\\theta$。",
     "画两个张角相同的扇形。半径从 1 增到 2 时，外侧弧长也变成两倍。取同样薄的一层，哪一层的面积更大？"),
    (("变上限", "链式", "复合函数", "内层", "sin(x^2)"),
     "令 $u=x^2$，把上限为 $x^2$ 的积分写成 $F(u)$。若被积函数是 $\\sin t$，则 $F'(u)=\\sin u$。再乘上 $du/dx=2x$，得到 $2x\\sin(x^2)$。如果外层换成 $\\sin u$，你能用同样的步骤求导吗？",
     "想象积分的上限在移动。面积对上限的变化率是上限处的函数值，上限对 $x$ 的变化率是 $2x$。把这两个变化率相乘，才得到面积对 $x$ 的变化率。"),
    (("极值", "拐点", "最值", "驻点", "端点"),
     "驻点只是候选点。比如 $x^3$ 在零点导数为零，但两侧仍递增。闭区间上的连续函数求最值时，要比较端点、内部驻点和内部不可导点的函数值。判断拐点则要检查两侧凹凸性是否改变。",
     "画出 $y=|x|$ 在 $[-1,2]$ 上的图像。最低点的导数存在吗？这个例子能解释为什么只检查驻点会漏解。"),
    (("换元", "凑微分"),
     "以定积分 $\\int_0^1 2x e^{x^2}\\,dx$ 为例，令 $u=x^2$ 后，$2x\\,dx=du$。把上下限也换成对应的 $u$ 值，再积分得 $e-1$。",
     "先只处理微分：若 $u=3x$，则 $du=3\\,dx$。把 $dx$ 单独写到等号左边，会得到什么？"),
    (("分部积分",),
     "由乘积求导得到分部积分公式 $\\int u\\,dv=uv-\\int v\\,du$。算 $\\int xe^x\\,dx$ 时取 $u=x$，得到 $xe^x-e^x+C$。",
     "把 $xe^x$ 求导会多出一项 $e^x$。要让导数只剩 $xe^x$，原函数里应该减去什么？"),
    (("等价无穷小", "无穷小", "tan", "加减项"),
     "以 $x$ 趋于零时的 $\\tan x-\\sin x$ 为例，两项的一阶主部都是 $x$，相减会抵消。先写成 $\\tan x(1-\\cos x)$，两个因子分别等价于 $x$ 和 $x^2/2$，所以原差式等价于 $x^3/2$。",
     "先看一个没有三角函数的例子：$x+x^3$ 和 $x$ 都等价于 $x$，但它们的差是 $x^3$。如果先把两项都换成 $x$，丢掉的是哪一项？"),
    (("x^x", "幂指函数", "对数求导"),
     "对 $y=x^x$（$x>0$）两边取自然对数，得到 $\\ln y=x\\ln x$。两边求导得 $y'/y=\\ln x+1$，所以 $y'=x^x(\\ln x+1)$。",
     "先看右边。$x\\ln x$ 是两个函数的乘积，求导时除了 $\\ln x$，还有一项 $x\\cdot(1/x)$。这项等于多少？"),
    (("连续", "可导", "函数值", "去心"),
     "极限看附近的趋势，连续还要求极限等于该点函数值。可导进一步要求左右差商趋于同一个数。比如 $|x|$ 在零点连续，但左右导数分别是 $-1$ 和 $1$。",
     "分别从零点的左右两侧沿 $y=|x|$ 向右走。两侧的高度变化方向相同吗？试着写出各自的斜率。"),
)


def _offline_teacher_reply(messages: list[dict[str, str]]) -> str:
    student_turns = [m["content"].strip().lower() for m in messages if m.get("role") == "user"]
    current = student_turns[-1] if student_turns else ""
    # A recap often names the old topic before the student asks a new question.
    question = re.split(r"那如果|那我再请教|换个问题|再问一下|另外想问", current)[-1]
    lessons = [lesson for lesson in _OFFLINE_LESSONS if any(k in question for k in lesson[0])]
    last_reply = next((m["content"] for m in reversed(messages) if m.get("role") == "assistant"), "")
    self_report = any(
        word in question for word in ("我懂了", "懂了", "明白了", "原来如此", "学会了", "知道了")
    ) and not any(w in question for w in ("没懂", "不懂", "不明白", "没听懂"))
    if self_report and len(student_turns) > 1:
        return (
            "听起来思路顺了不少！不过咱们趁热脱离提示，用下面这道小变式独立验一下，确认彻底拿下：\n"
            '[[ISSUE_PROBE: {"mode": "verify", "question_type": "symbolic"}]]'
        )
    needs_hint = any(word in question for word in ("没听懂", "没听明白", "没懂", "不明白", "不理解", "换个说法"))
    needs_hint |= question.strip("？?。 ") in {"为什么", "为什么呢", "然后呢", "能举个例子吗"}
    if needs_hint:
        if not lessons:
            lessons = [lesson for lesson in _OFFLINE_LESSONS if lesson[1] in last_reply]
        if lessons:
            return lessons[0][2]
        return "你是从哪一步开始跟不上的？把那一步的式子或那句话发给我，我们只看这一步。"
    if lessons:
        return " ".join(hint if explanation in last_reply else explanation for _, explanation, hint in lessons[:2])
    if len(student_turns) > 1:
        return "你用了哪一步推理得到这个结果？请贴出对应的算式，我们一起核对它成立的条件。"
    return "请把具体题目和你已经做到的那一步发给我，我们从你卡住的地方开始。"


def handle_calculus_mock(messages: list[dict[str, str]], purpose: str) -> str | None:
    if purpose == "calculus_teach":
        return _offline_teacher_reply(messages)

    joined = "\n".join(m.get("content", "") for m in messages)

    if purpose == "twin_update":
        kcs, miscs = [], []
        if "tan" in joined or "无穷小" in joined:
            kcs.append({"kc_id": "infinitesimal_equiv", "help_level": "none", "outcome": "incorrect", "reason": "独立作答中暴露加减项等价无穷小误区"})
            miscs.append({"misconception_id": "M03_equiv_infinitesimal_in_sum", "signal": "triggered", "evidence": "曾在 tan x - sin x 中直接替换为 x"})
        if "链式" in joined or "变上限" in joined or "sin(x^2)" in joined:
            kcs.append({"kc_id": "chain_product_rule", "help_level": "none", "outcome": "incorrect", "reason": "复合求导漏乘内层导数"})
            kcs.append({"kc_id": "ftc_definite_integral", "help_level": "hinted", "outcome": "partial", "reason": "变上限积分求导在提示下仅部分完成"})
            miscs.append({"misconception_id": "M07_chain_rule_drop_inner", "signal": "suspected", "evidence": "复合求导容易漏乘内层导数"})
            miscs.append({"misconception_id": "M24_ftc_var_limit_drop_chain", "signal": "suspected", "evidence": "变上限积分求导易漏乘上限导数"})
        if "洛必达" in joined:
            kcs.append({"kc_id": "lhopital_rule", "help_level": "hinted", "outcome": "correct", "reason": "在提示下辨认了洛必达法则未定式前提（待无提示验真）"})
            miscs.append({"misconception_id": "M13_lhopital_non_indeterminate", "signal": "suspected", "evidence": "需巩固代入判型习惯"})
        if "极值" in joined or "拐点" in joined or "端点" in joined:
            kcs.append({"kc_id": "monotonicity_extrema", "help_level": "none", "outcome": "incorrect", "reason": "混淆驻点与极值点充分条件"})
            kcs.append({"kc_id": "concavity_taylor", "help_level": "hinted", "outcome": "partial", "reason": "辨析二阶导为零与拐点关系"})
            miscs.append({"misconception_id": "M15_stationary_is_extremum", "signal": "triggered", "evidence": "曾认为 f'(x0)=0 必是极值点"})
        if "积分" in joined or "换元" in joined or "分部" in joined:
            kcs.append({"kc_id": "substitution_method", "help_level": "hinted", "outcome": "correct", "reason": "提示下完成换元 du 系数与换限（待独立验证）"})
            kcs.append({"kc_id": "integration_by_parts", "help_level": "none", "outcome": "incorrect", "reason": "分部积分符号与选 u 失误"})
        if not kcs:
            kcs.append({"kc_id": "limit_concept", "help_level": "self_report", "outcome": "none", "reason": "仅口头回应理解极限概念（待独立验证）"})
            kcs.append({"kc_id": "continuity_ivp", "help_level": "hinted", "outcome": "partial", "reason": "在反例提示下区分连续与可导"})
            miscs.append({"misconception_id": "M01_limit_equals_value", "signal": "suspected", "evidence": "易将极限值混同于该点函数值"})
        return json.dumps(
            {
                "kc_observations": kcs[:3],
                "misconception_updates": miscs[:3],
                "inferred_style": "偏好结合具体反例与分步提示理解微积分前提条件",
                "effective_cue": "用具体反例戳破前提遗漏",
                "summary": "已按无提示独立作答、提示下作答与口头表述区分更新学习记录。",
            },
            ensure_ascii=False,
        )

    if purpose == "post_teach_predict":
        taught, addressed = [], []
        if "无穷小" in joined or "tan" in joined:
            taught.append({"kc_id": "infinitesimal_equiv", "effectiveness": "strong", "reason": "通过高阶余项与反例清晰讲透加减项不可随意替换"})
            addressed.append({"misconception_id": "M03_equiv_infinitesimal_in_sum", "remediation_quality": "clear"})
        if "链式" in joined or "变上限" in joined or "sin(x^2)" in joined:
            taught.append({"kc_id": "chain_product_rule", "effectiveness": "strong", "reason": "用剥洋葱类比讲清逐层乘内层导数"})
            taught.append({"kc_id": "ftc_definite_integral", "effectiveness": "mild", "reason": "联动示范变上限复合求导"})
            addressed.append({"misconception_id": "M07_chain_rule_drop_inner", "remediation_quality": "clear"})
            addressed.append({"misconception_id": "M24_ftc_var_limit_drop_chain", "remediation_quality": "partial"})
        if "洛必达" in joined:
            taught.append({"kc_id": "lhopital_rule", "effectiveness": "strong", "reason": "强调先代入判型再使用洛必达"})
            addressed.append({"misconception_id": "M13_lhopital_non_indeterminate", "remediation_quality": "clear"})
        if not taught:
            taught.append({"kc_id": "limit_concept", "effectiveness": "mild", "reason": "结合定义与例题做了基础梳理"})
        return json.dumps(
            {"taught_kcs": taught[:3], "addressed_misconceptions": addressed[:3]},
            ensure_ascii=False,
        )

    if purpose == "course_compile":
        m = re.search(r"片段 #(\d+)", joined)
        idx = int(m.group(1)) if m else 1
        return json.dumps(
            {
                "module": f"第{idx}章 核心概念与方法",
                "kcs": [
                    {
                        "id": f"auto_kc_{idx}_base",
                        "name": f"核心定义与基本性质 {idx}",
                        "description": "掌握基本定义、前提条件与典型适用边界。",
                        "prerequisites": [],
                        "key_formulas": [],
                    },
                    {
                        "id": f"auto_kc_{idx}_app",
                        "name": f"综合计算与方法应用 {idx}",
                        "description": "结合基本性质完成规范推导与变形计算。",
                        "prerequisites": [f"auto_kc_{idx}_base"],
                        "key_formulas": [],
                    },
                ],
                "misconceptions": [
                    {
                        "kc_id": f"auto_kc_{idx}_app",
                        "name": f"忽略定理前提条件直接套用公式({idx})",
                        "trigger_condition": "边界条件不满足或存在奇点时",
                        "error_manifestation": "未验证前提直接套结论导致结果错误",
                        "root_cause": "只记结论形式忽略适用边界",
                        "remediation_hint": "用反例展示前提失效时的反常结果",
                    }
                ],
            },
            ensure_ascii=False,
        )

    return None
