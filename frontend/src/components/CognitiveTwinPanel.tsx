import { useState } from 'react';
import { Activity, AlertTriangle, ChevronDown, ChevronRight, ClipboardList, ShieldCheck } from 'lucide-react';
import type { CalculusOntology, CognitiveTwinState } from '../types';

interface Props {
  twin: CognitiveTwinState;
  ontology: CalculusOntology;
}

function statusBadge(gateStatus?: string) {
  if (gateStatus === 'verified_mastered') {
    return { label: '已独立掌握', cls: 'bg-emerald-50 text-emerald-700 border-emerald-200/80' };
  }
  if (gateStatus === 'needs_verification') {
    return { label: '待独立验证', cls: 'bg-amber-50 text-amber-700 border-amber-200/80' };
  }
  if (gateStatus === 'struggling') {
    return { label: '薄弱 / 误区', cls: 'bg-rose-50 text-rose-700 border-rose-200/80' };
  }
  return { label: '未涉及', cls: 'bg-slate-100/80 text-slate-400 border-slate-200/60' };
}

export function CognitiveTwinPanel({ twin, ontology }: Props) {
  const [checklistExpanded, setChecklistExpanded] = useState(false);
  const [manualToggle, setManualToggle] = useState<Record<string, boolean>>({});

  const activeMiscs = Object.values(twin.misconceptions)
    .filter((m) => m.status === 'confirmed' || m.status === 'suspected' || m.status === 'resolved')
    .sort((a, b) => (b.support_count ?? 0) - (a.support_count ?? 0));
  const clearedMiscs = Object.values(twin.misconceptions).filter(
    (m) => m.status === 'cleared' || m.status === 'resolved'
  );

  const ledger = twin.kc_evidence_ledger ?? {};
  const kcNameMap = Object.fromEntries(ontology.kcs.map((k) => [k.id, k.name]));
  const verifiedCount = Object.values(ledger).filter((r) => r.gate_status === 'verified_mastered').length;
  const pendingList = twin.pending_verify_kcs ?? [];
  const strugglingCount = Object.values(ledger).filter((r) => r.gate_status === 'struggling').length;
  const activeBugCount =
    activeMiscs.filter((m) => m.status === 'confirmed' || m.status === 'suspected').length +
    (twin.dynamic_misconceptions ?? []).filter((d) => d.status === 'confirmed' || d.status === 'suspected').length;

  const observedSet = new Set(twin.observed_kcs);
  const isModOpen = (mod: string, modKcs: typeof ontology.kcs) => {
    if (mod in manualToggle) return manualToggle[mod];
    return modKcs.some((k) => observedSet.has(k.id));
  };

  return (
    <div className="h-full overflow-y-auto px-4 py-4 flex flex-col gap-4 bg-white">
      <div className="flex items-center justify-between pb-3 border-b border-zinc-100">
        <div className="flex items-center gap-1.5 text-zinc-900 font-semibold text-xs tracking-tight">
          <ClipboardList className="w-3.5 h-3.5 text-zinc-500" />
          <span>学习档案</span>
        </div>
        <span className="text-[11px] text-zinc-400 tabular-nums">
          已涉及 {twin.observed_kcs.length} / {ontology.kcs.length}
        </span>
      </div>

      {/* 三项核心状态统计 */}
      <div className="grid grid-cols-3 gap-2">
        <div className="bg-zinc-50/90 rounded-xl py-2.5 px-2.5 border border-zinc-200/60">
          <div className="flex items-center gap-1.5 text-[11px] text-zinc-500">
            <span className="w-1.5 h-1.5 rounded-full bg-emerald-500" />
            <span>已掌握</span>
          </div>
          <div className="text-lg font-semibold text-zinc-900 mt-1 tabular-nums">{verifiedCount}</div>
        </div>
        <div className="bg-zinc-50/90 rounded-xl py-2.5 px-2.5 border border-zinc-200/60">
          <div className="flex items-center gap-1.5 text-[11px] text-zinc-500">
            <span className="w-1.5 h-1.5 rounded-full bg-amber-500" />
            <span>待验真</span>
          </div>
          <div className="text-lg font-semibold text-zinc-900 mt-1 tabular-nums">{pendingList.length}</div>
        </div>
        <div className="bg-zinc-50/90 rounded-xl py-2.5 px-2.5 border border-zinc-200/60">
          <div className="flex items-center gap-1.5 text-[11px] text-zinc-500">
            <span className="w-1.5 h-1.5 rounded-full bg-rose-500" />
            <span>活跃误解</span>
          </div>
          <div className="text-lg font-semibold text-zinc-900 mt-1 tabular-nums">{Math.max(strugglingCount, activeBugCount)}</div>
        </div>
      </div>

      {/* 待独立验证清单 */}
      {pendingList.length > 0 && (
        <div className="bg-amber-50/50 border border-amber-200/65 rounded-xl p-3 space-y-2">
          <div className="text-[11px] font-medium text-amber-900 flex items-center justify-between">
            <span>待独立验证</span>
            <span className="text-[10px] text-amber-700/80 font-normal">需连续 2 次无提示过关</span>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {pendingList.map((kid) => {
              const rec = ledger[kid];
              const passedOne = (rec?.recent_independent_outcomes?.slice(-1)[0] ?? 0) === 1;
              return (
                <span
                  key={kid}
                  className="inline-flex items-center gap-1.5 text-[11px] px-2 py-0.5 rounded-md bg-white border border-amber-200/80 text-amber-900 shadow-2xs"
                  title={rec ? `独立对${rec.unassisted_correct}次 · 提示下做对${rec.hinted_correct}次 · 已讲${rec.explain_count}次` : ''}
                >
                  <span>{kcNameMap[kid] ?? kid}</span>
                  <span className="flex items-center gap-0.5">
                    <span className={`w-1.5 h-1.5 rounded-full ${passedOne ? 'bg-emerald-500' : 'bg-amber-300'}`} />
                    <span className="w-1.5 h-1.5 rounded-full bg-zinc-200" />
                  </span>
                </span>
              );
            })}
          </div>
        </div>
      )}

      {/* 已排雷误解免疫清单 */}
      {clearedMiscs.length > 0 && (
        <div className="bg-emerald-50/50 border border-emerald-200/70 rounded-xl p-3 space-y-2">
          <div className="flex items-center gap-1.5 text-[11px] font-medium text-emerald-800">
            <ShieldCheck className="w-3.5 h-3.5 text-emerald-600" />
            <span>已排雷 / 误解免疫（{clearedMiscs.length}）</span>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {clearedMiscs.slice(0, 6).map((m) => (
              <span
                key={m.misconception_id}
                className="text-[11px] px-2 py-0.5 rounded-md bg-white border border-emerald-200 text-emerald-800"
                title={m.evidence || '已通过无提示探针验证'}
              >
                ✓ {m.name}
              </span>
            ))}
          </div>
        </div>
      )}

      {/* 个人错因本 */}
      <div className="space-y-2">
        <div className="flex items-center gap-1.5 text-[11px] font-medium text-slate-500">
          <AlertTriangle className="w-3.5 h-3.5 text-amber-500" />
          <span>个人错因本</span>
        </div>
        {activeMiscs.length === 0 && (twin.dynamic_misconceptions?.length ?? 0) === 0 ? (
          <div className="text-xs text-slate-400 bg-slate-50/80 border border-slate-200/60 rounded-xl px-3 py-2.5">
            暂未记录到明显误解，练习中出现的易错点会自动汇总到这里。
          </div>
        ) : (
          <div className="space-y-1.5">
            {activeMiscs.slice(0, 6).map((m) => (
              <div key={m.misconception_id} className="text-xs bg-rose-50/40 border border-rose-200/60 rounded-lg p-2.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-medium text-slate-800">{m.name}</span>
                  <span className="text-[10px] px-1.5 py-0.5 rounded bg-white border border-rose-200 text-rose-700 shrink-0">
                    {m.status === 'confirmed' ? '已确认' : m.status === 'resolved' ? '已纠正' : '疑似'}
                    {(m.support_count ?? 0) > 0 ? ` · ${m.support_count}次` : ''}
                  </span>
                </div>
                {m.evidence && <div className="text-[11px] text-slate-500 mt-1">{m.evidence}</div>}
              </div>
            ))}
            {(twin.dynamic_misconceptions ?? []).slice(0, 4).map((d) => (
              <div key={d.id} className="text-xs bg-zinc-50 border border-zinc-200/80 rounded-lg p-2.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-medium text-zinc-900">{d.name}</span>
                  <span className="text-[10px] px-1.5 py-0.5 rounded bg-white border border-zinc-200 text-zinc-600 shrink-0">
                    动态发现 · {d.status === 'confirmed' ? '已确认' : d.status === 'resolved' ? '已纠正' : '疑似'}
                  </span>
                </div>
                {d.error_pattern && <div className="text-[11px] text-zinc-500 mt-1">{d.error_pattern}</div>}
              </div>
            ))}
          </div>
        )}
      </div>

      {/* 整体可折叠的微积分知识清单 */}
      <div className="pt-2 border-t border-slate-100 space-y-2">
        <button
          type="button"
          onClick={() => setChecklistExpanded((v) => !v)}
          className="w-full flex items-center justify-between px-2.5 py-2 rounded-xl bg-slate-50 hover:bg-slate-100/80 border border-slate-200/60 transition"
        >
          <span className="flex items-center gap-1.5 text-xs font-medium text-slate-700">
            {checklistExpanded ? (
              <ChevronDown className="w-3.5 h-3.5 text-slate-400" />
            ) : (
              <ChevronRight className="w-3.5 h-3.5 text-slate-400" />
            )}
            <Activity className="w-3.5 h-3.5 text-slate-400" />
            <span>微积分知识清单（{ontology.modules.length} 章）</span>
          </span>
          <span className="text-[11px] text-slate-400">
            {checklistExpanded ? '收起' : `${verifiedCount}/${ontology.kcs.length}`}
          </span>
        </button>

        {checklistExpanded && (
          <div className="space-y-1.5">
            {ontology.modules.map((mod) => {
              const modKcs = ontology.kcs.filter((k) => k.module === mod);
              const modVerified = modKcs.filter((k) => ledger[k.id]?.gate_status === 'verified_mastered').length;
              const open = isModOpen(mod, modKcs);
              return (
                <div key={mod} className="border border-slate-200/60 rounded-xl overflow-hidden bg-slate-50/40">
                  <button
                    type="button"
                    onClick={() => setManualToggle((prev) => ({ ...prev, [mod]: !open }))}
                    className="w-full flex items-center justify-between px-2.5 py-2 text-left hover:bg-slate-100/60 transition"
                  >
                    <span className="flex items-center gap-1 text-[11px] font-medium text-slate-700 truncate">
                      {open ? (
                        <ChevronDown className="w-3.5 h-3.5 text-slate-400 shrink-0" />
                      ) : (
                        <ChevronRight className="w-3.5 h-3.5 text-slate-400 shrink-0" />
                      )}
                      <span className="truncate">{mod}</span>
                    </span>
                    <span className="text-[10px] text-slate-400 shrink-0 ml-2">
                      {modVerified}/{modKcs.length}
                    </span>
                  </button>
                  {open && (
                    <div className="px-2.5 pb-2 pt-0.5 space-y-1 bg-white">
                      {modKcs.map((kc) => {
                        const rec = ledger[kc.id];
                        const badge = statusBadge(rec?.gate_status);
                        const hasLedger =
                          rec &&
                          rec.unassisted_correct +
                            rec.unassisted_wrong +
                            rec.hinted_correct +
                            rec.hinted_wrong +
                            rec.self_report_understood +
                            rec.explain_count >
                            0;
                        return (
                          <div key={kc.id} className="py-1.5 border-b border-slate-50 last:border-0">
                            <div className="flex items-center justify-between text-xs gap-2">
                              <span className="text-slate-700 truncate" title={kc.description}>
                                {kc.name}
                              </span>
                              <span className={`text-[10px] px-1.5 py-0.5 rounded border shrink-0 ${badge.cls}`}>
                                {badge.label}
                              </span>
                            </div>
                            {hasLedger && (
                              <div className="text-[10px] text-slate-400 flex flex-wrap gap-x-2 mt-0.5">
                                <span>独立 {rec.unassisted_correct}对/{rec.unassisted_wrong}错</span>
                                {rec.hinted_correct > 0 && <span>提示下做对 {rec.hinted_correct}</span>}
                                {rec.self_report_understood > 0 && <span>口头说懂 {rec.self_report_understood}</span>}
                                {rec.explain_count > 0 && <span>已讲解 {rec.explain_count}次</span>}
                              </div>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
