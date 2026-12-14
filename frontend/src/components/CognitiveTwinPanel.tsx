import { useState } from 'react';
import { Activity, AlertTriangle, Brain, ChevronDown, ChevronRight, Eye, Sparkles } from 'lucide-react';
import type { CalculusOntology, CognitiveTwinState, DiagnosticProbeItem } from '../types';

interface Props {
  twin: CognitiveTwinState;
  ontology: CalculusOntology;
  studentName: string;
  mode: 'simulated' | 'human';
  livePredictedScore?: number;
  liveMaxScore?: number;
  liveScoreDelta?: number;
  liveScoreCiLow?: number;
  liveScoreCiHigh?: number;
  liveUnobservedRatio?: number;
  recommendedProbes?: DiagnosticProbeItem[];
}

function uncertaintyTag(u: number) {
  if (u >= 0.72) return { label: '未探测', cls: 'bg-slate-100 text-slate-500 border-slate-200' };
  if (u >= 0.40) return { label: '评估中', cls: 'bg-amber-50 text-amber-700 border-amber-200' };
  return { label: '已看清', cls: 'bg-emerald-50 text-emerald-700 border-emerald-200' };
}

function masteryBarColor(m: number, u: number) {
  if (u >= 0.72) return 'bg-slate-300';
  if (m >= 0.72) return 'bg-emerald-500';
  if (m >= 0.48) return 'bg-amber-500';
  return 'bg-rose-500';
}

export function CognitiveTwinPanel({
  twin,
  ontology,
  studentName,
  mode,
  livePredictedScore,
  liveMaxScore = 100,
  liveScoreDelta = 0,
  liveScoreCiLow,
  liveScoreCiHigh,
  liveUnobservedRatio,
  recommendedProbes,
}: Props) {
  const [manualToggle, setManualToggle] = useState<Record<string, boolean>>({});
  const activeMiscs = Object.values(twin.misconceptions)
    .filter((m) => m.status !== 'unobserved' || m.probability >= 0.4)
    .sort((a, b) => b.probability - a.probability);

  const avgUnc =
    Object.values(twin.uncertainty).reduce((a, b) => a + b, 0) /
    Math.max(1, Object.values(twin.uncertainty).length);

  const observedSet = new Set(twin.observed_kcs);
  const deltaKcs = new Set(twin.last_turn_deltas.map((d) => d.kc_id));
  const isModOpen = (mod: string, idx: number, modKcs: typeof ontology.kcs) => {
    if (mod in manualToggle) return manualToggle[mod];
    const hasActivity = modKcs.some((k) => observedSet.has(k.id) || deltaKcs.has(k.id));
    return hasActivity || (twin.observed_kcs.length === 0 && idx < 2);
  };

  return (
    <div className="bg-white border border-slate-200 rounded-2xl p-4 shadow-sm flex flex-col gap-4 h-full overflow-y-auto">
      <div className="flex items-start justify-between gap-2 border-b border-slate-100 pb-3">
        <div>
          <div className="flex items-center gap-1.5 text-indigo-700 font-semibold text-sm">
            <Brain className="w-4 h-4" />
            <span>教师眼中的学生认知孪生体 P̂<sub>{twin.turn}</sub></span>
          </div>
          <div className="text-xs text-slate-500 mt-0.5">{studentName}</div>
        </div>
        <span className="text-[11px] px-2 py-0.5 rounded-full bg-indigo-50 text-indigo-700 border border-indigo-200 font-medium">
          {mode === 'human' ? '实时公开给学习者' : '严格盲态推断'}
        </span>
      </div>

      {/* 实时预估考分卡片（方式 A：带 90% 置信区间 + 最小补测推荐） */}
      {livePredictedScore !== undefined && (
        <div className="bg-gradient-to-r from-indigo-600 to-violet-600 text-white rounded-xl p-3 shadow-sm space-y-2">
          <div className="flex items-center justify-between gap-2">
            <div>
              <div className="text-[11px] text-indigo-100 font-medium">实时预估考分（方式 A · 90% 置信区间）</div>
              <div className="flex items-baseline gap-1.5 mt-0.5">
                <span className="text-2xl font-bold tracking-tight">{livePredictedScore.toFixed(1)}</span>
                {liveScoreCiLow !== undefined && liveScoreCiHigh !== undefined ? (
                  <span className="text-xs text-indigo-100 font-mono">
                    [{liveScoreCiLow.toFixed(1)}, {liveScoreCiHigh.toFixed(1)}]
                  </span>
                ) : (
                  <span className="text-xs text-indigo-200">/ {liveMaxScore} 分</span>
                )}
              </div>
            </div>
            <div className="text-right">
              {twin.turn > 0 && Math.abs(liveScoreDelta) >= 0.05 ? (
                <span
                  className={`inline-block text-xs font-semibold px-2 py-0.5 rounded-full ${
                    liveScoreDelta > 0
                      ? 'bg-emerald-400/25 text-emerald-100 border border-emerald-300/40'
                      : 'bg-rose-400/25 text-rose-100 border border-rose-300/40'
                  }`}
                >
                  较上轮 {liveScoreDelta > 0 ? `+${liveScoreDelta.toFixed(1)}` : liveScoreDelta.toFixed(1)} 分
                </span>
              ) : (
                <span className="inline-block text-[10px] px-2 py-0.5 rounded-full bg-white/15 text-indigo-100">
                  随对话实时更新
                </span>
              )}
              <div className="text-[10px] text-indigo-200 mt-1">
                {liveUnobservedRatio !== undefined
                  ? `未观测考点权重 ${Math.round(liveUnobservedRatio * 100)}%`
                  : '无需考试即可查看当前水平'}
              </div>
            </div>
          </div>

          {recommendedProbes && recommendedProbes.length > 0 && (
            <div className="bg-white/10 rounded-lg px-2.5 py-2 text-[11px] space-y-1 border border-white/15">
              <div className="font-medium text-indigo-100 flex items-center justify-between">
                <span>考前最小补测建议（快速收窄区间）</span>
                <span className="text-[10px] text-indigo-200">高信息增益 Top {recommendedProbes.length}</span>
              </div>
              {recommendedProbes.slice(0, 2).map((p) => (
                <div key={p.question_id} className="flex items-center justify-between gap-2 text-[10px] text-white/95">
                  <span className="truncate">
                    <span className="font-mono font-semibold">{p.question_id}</span> · {p.module}（{p.title}）
                  </span>
                  <span className="shrink-0 font-mono text-emerald-200">区间约缩 -{p.expected_ci_reduction}分</span>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* 顶部概览指标 */}
      <div className="grid grid-cols-3 gap-2 text-center">
        <div className="bg-slate-50 rounded-xl p-2 border border-slate-100">
          <div className="text-[11px] text-slate-500">已探测知识点</div>
          <div className="text-lg font-bold text-indigo-700">
            {twin.observed_kcs.length}/{ontology.kcs.length}
          </div>
        </div>
        <div className="bg-slate-50 rounded-xl p-2 border border-slate-100">
          <div className="text-[11px] text-slate-500">全局能力 θ̂</div>
          <div className="text-lg font-bold text-emerald-700">
            {Math.round((twin.latent_theta ?? 0.5) * 100)}%
          </div>
        </div>
        <div className="bg-slate-50 rounded-xl p-2 border border-slate-100">
          <div className="text-[11px] text-slate-500">平均不确定度</div>
          <div className="text-lg font-bold text-amber-600">{Math.round(avgUnc * 100)}%</div>
        </div>
      </div>
      <div className="flex items-center justify-between text-[11px] text-slate-500 bg-slate-50/70 border border-slate-100 rounded-lg px-2.5 py-1.5">
        <span>第 {twin.turn} 轮 · 在线推断学习率 η̂ = {((twin.inferred_learning_rate ?? 0.18) * 100).toFixed(0)}%</span>
        <span>待闭环复核：{twin.pending_verify_kcs?.length ?? 0} 项</span>
      </div>

      {/* 教师认知摘要与个性化学习画像 */}
      <div className="bg-indigo-50/60 border border-indigo-100 rounded-xl p-3 text-xs text-slate-700 leading-relaxed space-y-1.5">
        <div className="flex items-center gap-1 text-indigo-700 font-semibold">
          <Eye className="w-3.5 h-3.5" />
          <span>教师当前认知判断</span>
        </div>
        <div>{twin.summary}</div>
        {twin.inferred_style && (
          <div className="text-[11px] text-indigo-800 bg-white/80 border border-indigo-100 rounded-lg px-2 py-1">
            <span className="font-semibold">推断学习风格：</span>{twin.inferred_style}
          </div>
        )}
        {twin.effective_cues && twin.effective_cues.length > 0 && (
          <div className="flex flex-wrap gap-1 pt-0.5">
            {twin.effective_cues.map((cue, idx) => (
              <span key={idx} className="text-[10px] px-1.5 py-0.5 rounded-md bg-emerald-50 text-emerald-700 border border-emerald-200">
                有效讲法：{cue}
              </span>
            ))}
          </div>
        )}
        {twin.lesson_milestones && twin.lesson_milestones.length > 0 && (
          <div className="pt-1 border-t border-indigo-100/80 space-y-0.5">
            <div className="text-[10px] font-semibold text-indigo-700">长程教学里程碑</div>
            {twin.lesson_milestones.slice(-4).map((ms, idx) => (
              <div key={idx} className="text-[10px] text-slate-600 truncate" title={ms}>
                · {ms}
              </div>
            ))}
          </div>
        )}
      </div>

      {/* 本轮认知更新日志 */}
      {twin.last_turn_deltas.length > 0 && (
        <div className="space-y-1.5">
          <div className="flex items-center gap-1 text-xs font-semibold text-slate-700">
            <Sparkles className="w-3.5 h-3.5 text-indigo-600" />
            <span>本轮孪生体更新轨迹</span>
          </div>
          <div className="space-y-1.5">
            {twin.last_turn_deltas.map((d, i) => {
              const diff = Math.round((d.new_mastery - d.prev_mastery) * 100);
              return (
                <div key={i} className="text-xs bg-slate-50 border border-slate-200/80 rounded-lg px-2.5 py-2">
                  <div className="flex items-center justify-between font-medium text-slate-800">
                    <span>{d.kc_name}</span>
                    <span className={diff >= 0 ? 'text-emerald-600' : 'text-rose-600'}>
                      {Math.round(d.prev_mastery * 100)}% → {Math.round(d.new_mastery * 100)}% ({diff >= 0 ? `+${diff}%` : `${diff}%`})
                    </span>
                  </div>
                  <div className="text-[11px] text-slate-500 mt-0.5">{d.reason}</div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* 全微积分分章知识点掌握度与不确定度（按章折叠） */}
      <div className="space-y-2.5">
        <div className="flex items-center justify-between text-xs font-semibold text-slate-700">
          <span className="flex items-center gap-1">
            <Activity className="w-3.5 h-3.5 text-indigo-600" />
            全微积分 {ontology.kcs.length} 知识点画像（{ontology.modules.length} 章）
          </span>
          <span className="text-[10px] font-normal text-slate-400">灰未测 · 红薄弱 · 黄中等 · 绿掌握</span>
        </div>

        {ontology.modules.map((mod, idx) => {
          const modKcs = ontology.kcs.filter((k) => k.module === mod);
          const obsCnt = modKcs.filter((k) => observedSet.has(k.id)).length;
          const modTheta = twin.module_theta?.[mod] ?? twin.latent_theta ?? 0.5;
          const open = isModOpen(mod, idx, modKcs);
          return (
            <div key={mod} className="border border-slate-100 rounded-xl overflow-hidden bg-slate-50/40">
              <button
                type="button"
                onClick={() => setManualToggle((prev) => ({ ...prev, [mod]: !open }))}
                className="w-full flex items-center justify-between px-2.5 py-1.5 text-left hover:bg-slate-100/70 transition"
              >
                <span className="flex items-center gap-1 text-[11px] font-semibold text-slate-700">
                  {open ? <ChevronDown className="w-3.5 h-3.5 text-slate-400" /> : <ChevronRight className="w-3.5 h-3.5 text-slate-400" />}
                  {mod}
                </span>
                <span className="flex items-center gap-2 text-[10px] text-slate-500">
                  <span>已测 {obsCnt}/{modKcs.length}</span>
                  <span className="font-mono font-semibold text-indigo-700">θ̂={Math.round(modTheta * 100)}%</span>
                </span>
              </button>
              {open && (
                <div className="px-2.5 pb-2.5 pt-1 space-y-1.5 bg-white">
                  {modKcs.map((kc) => {
                    const m = twin.mastery[kc.id] ?? 0.5;
                    const u = twin.uncertainty[kc.id] ?? 0.9;
                    const tag = uncertaintyTag(u);
                    return (
                      <div key={kc.id} className="space-y-0.5">
                        <div className="flex items-center justify-between text-xs">
                          <span className="text-slate-700 truncate pr-2" title={kc.description}>
                            {kc.name}
                          </span>
                          <div className="flex items-center gap-1.5 shrink-0">
                            <span className={`text-[10px] px-1.5 py-0.2 rounded border ${tag.cls}`}>{tag.label}</span>
                            <span className="font-mono text-[11px] text-slate-600 w-8 text-right">
                              {Math.round(m * 100)}%
                            </span>
                          </div>
                        </div>
                        <div className="w-full h-1.5 bg-slate-100 rounded-full overflow-hidden">
                          <div
                            className={`h-full rounded-full transition-all duration-300 ${masteryBarColor(m, u)}`}
                            style={{ width: `${Math.round(m * 100)}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          );
        })}
      </div>

      {/* 追踪到的微积分经典误解 */}
      <div className="space-y-1.5 pt-2 border-t border-slate-100">
        <div className="flex items-center gap-1 text-xs font-semibold text-slate-700">
          <AlertTriangle className="w-3.5 h-3.5 text-amber-500" />
          <span>追踪到的微积分经典误解</span>
        </div>
        {activeMiscs.length === 0 ? (
          <div className="text-xs text-slate-400 bg-slate-50 rounded-lg p-2.5">
            暂未在对话中检测到明确的经典误解，继续对话后教师会自动标注。
          </div>
        ) : (
          <div className="space-y-1.5">
            {activeMiscs.slice(0, 6).map((m) => (
              <div key={m.misconception_id} className="text-xs bg-amber-50/70 border border-amber-200/80 rounded-lg p-2.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-medium text-slate-800">{m.name}</span>
                  <span className="text-[10px] px-1.5 py-0.5 rounded bg-white border border-amber-300 text-amber-800 shrink-0">
                    {m.status === 'confirmed' ? '已确认' : m.status === 'resolved' ? '已纠正' : '疑似'} · {Math.round(m.probability * 100)}%
                  </span>
                </div>
                {m.evidence && <div className="text-[11px] text-slate-600 mt-1">{m.evidence}</div>}
              </div>
            ))}
          </div>
        )}
      </div>

      {/* 开放世界动态发现的个人错因本 */}
      {(twin.dynamic_misconceptions?.length ?? 0) > 0 && (
        <div className="space-y-1.5 pt-2 border-t border-slate-100">
          <div className="flex items-center justify-between text-xs font-semibold text-slate-700">
            <span className="flex items-center gap-1">
              <Sparkles className="w-3.5 h-3.5 text-fuchsia-600" />
              <span>动态发现的个人错因本</span>
            </span>
            <span className="text-[10px] font-normal text-slate-400">开放世界自动捕获</span>
          </div>
          <div className="space-y-1.5">
            {(twin.dynamic_misconceptions ?? []).slice(0, 6).map((d) => (
              <div key={d.id} className="text-xs bg-fuchsia-50/60 border border-fuchsia-200/80 rounded-lg p-2.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-medium text-slate-800">{d.name}</span>
                  <span className="text-[10px] px-1.5 py-0.5 rounded bg-white border border-fuchsia-300 text-fuchsia-800 shrink-0">
                    {d.status === 'confirmed' ? '已确认' : d.status === 'resolved' ? '已纠正' : '疑似'} · {Math.round(d.probability * 100)}% · {d.occurrences}次
                  </span>
                </div>
                {d.error_pattern && <div className="text-[11px] text-slate-600 mt-1">模式：{d.error_pattern}</div>}
                {d.evidence_quotes?.length > 0 && (
                  <div className="text-[10px] text-slate-500 mt-1 italic">“{d.evidence_quotes[d.evidence_quotes.length - 1]}”</div>
                )}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
