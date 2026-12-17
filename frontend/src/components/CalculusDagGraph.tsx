import { useMemo, useState } from 'react';
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  Maximize2,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import type { CalculusKC, CalculusOntology, CognitiveTwinState } from '../types';

interface Props {
  ontology: CalculusOntology;
  twin?: CognitiveTwinState | null;
}

interface PositionedNode {
  kc: CalculusKC;
  x: number;
  y: number;
  layer: number;
}

const NODE_W = 164;
const NODE_H = 54;
const COL_GAP = 72;
const ROW_GAP = 24;
const PAD_X = 36;
const PAD_Y = 32;

function statusColors(gateStatus?: string, isSelected = false) {
  if (isSelected) {
    return {
      fill: '#0f172a',
      stroke: '#0f172a',
      text: '#ffffff',
      sub: '#cbd5e1',
      badge: '已选中',
    };
  }
  if (gateStatus === 'verified_mastered') {
    return {
      fill: '#ecfdf5',
      stroke: '#34d399',
      text: '#065f46',
      sub: '#059669',
      badge: '已独立掌握',
    };
  }
  if (gateStatus === 'needs_verification') {
    return {
      fill: '#fffbeb',
      stroke: '#fbbf24',
      text: '#92400e',
      sub: '#b45309',
      badge: '待独立验证',
    };
  }
  if (gateStatus === 'struggling') {
    return {
      fill: '#fff1f2',
      stroke: '#fb7185',
      text: '#9f1239',
      sub: '#e11d48',
      badge: '薄弱 / 误区',
    };
  }
  return {
    fill: '#ffffff',
    stroke: '#cbd5e1',
    text: '#1e293b',
    sub: '#64748b',
    badge: '未涉及',
  };
}

export function CalculusDagGraph({ ontology, twin }: Props) {
  const [selectedModule, setSelectedModule] = useState<string>(ontology.modules[0] || 'ALL');
  const [selectedKcId, setSelectedKcId] = useState<string>(ontology.kcs[0]?.id || '');
  const [zoom, setZoom] = useState<number>(1);

  const kcMap = useMemo(
    () => Object.fromEntries(ontology.kcs.map((k) => [k.id, k])),
    [ontology.kcs]
  );

  const miscByKc = useMemo(() => {
    const map: Record<string, typeof ontology.misconceptions> = {};
    for (const m of ontology.misconceptions) {
      (map[m.kc_id] ||= []).push(m);
    }
    return map;
  }, [ontology.misconceptions]);

  const { parentsMap, childrenMap } = useMemo(() => {
    const pMap: Record<string, string[]> = {};
    const cMap: Record<string, string[]> = {};
    for (const e of ontology.edges) {
      if (!kcMap[e.source] || !kcMap[e.target]) continue;
      (pMap[e.target] ||= []).push(e.source);
      (cMap[e.source] ||= []).push(e.target);
    }
    return { parentsMap: pMap, childrenMap: cMap };
  }, [ontology.edges, kcMap]);

  // Visible KCs & edges based on module filter (when filtering a chapter, include direct 1-hop prereqs for context)
  const { visibleKcs, visibleEdges } = useMemo(() => {
    if (selectedModule === 'ALL') {
      return { visibleKcs: ontology.kcs, visibleEdges: ontology.edges };
    }
    const coreIds = new Set(ontology.kcs.filter((k) => k.module === selectedModule).map((k) => k.id));
    const expandedIds = new Set(coreIds);
    for (const kid of coreIds) {
      for (const p of parentsMap[kid] || []) {
        expandedIds.add(p);
      }
    }
    const kcs = ontology.kcs.filter((k) => expandedIds.has(k.id));
    const edges = ontology.edges.filter((e) => expandedIds.has(e.source) && expandedIds.has(e.target));
    return { visibleKcs: kcs, visibleEdges: edges };
  }, [ontology.kcs, ontology.edges, selectedModule, parentsMap]);

  // Topological layered layout (longest path from roots)
  const { nodes, nodeById, width, height } = useMemo(() => {
    const visibleSet = new Set(visibleKcs.map((k) => k.id));
    const inDeg: Record<string, number> = {};
    const adj: Record<string, string[]> = {};
    for (const k of visibleKcs) {
      inDeg[k.id] = 0;
      adj[k.id] = [];
    }
    for (const e of visibleEdges) {
      if (visibleSet.has(e.source) && visibleSet.has(e.target)) {
        adj[e.source].push(e.target);
        inDeg[e.target] += 1;
      }
    }

    const layer: Record<string, number> = {};
    const queue = visibleKcs.filter((k) => inDeg[k.id] === 0).map((k) => k.id);
    for (const id of queue) layer[id] = 0;

    let head = 0;
    while (head < queue.length) {
      const u = queue[head++];
      for (const v of adj[u] || []) {
        layer[v] = Math.max(layer[v] ?? 0, (layer[u] ?? 0) + 1);
        inDeg[v] -= 1;
        if (inDeg[v] === 0) queue.push(v);
      }
    }
    for (const k of visibleKcs) {
      if (layer[k.id] === undefined) layer[k.id] = 0;
    }

    const columns: Record<number, CalculusKC[]> = {};
    for (const k of visibleKcs) {
      (columns[layer[k.id]] ||= []).push(k);
    }

    const maxLayer = Math.max(0, ...Object.keys(columns).map(Number));
    const maxColLen = Math.max(1, ...Object.values(columns).map((col) => col.length));
    const totalH = PAD_Y * 2 + maxColLen * NODE_H + Math.max(0, maxColLen - 1) * ROW_GAP;
    const totalW = PAD_X * 2 + (maxLayer + 1) * NODE_W + maxLayer * COL_GAP;

    const positioned: PositionedNode[] = [];
    const byId: Record<string, PositionedNode> = {};
    for (let l = 0; l <= maxLayer; l++) {
      const col = columns[l] || [];
      const colH = col.length * NODE_H + Math.max(0, col.length - 1) * ROW_GAP;
      const startY = Math.max(PAD_Y, (totalH - colH) / 2);
      col.forEach((kc, idx) => {
        const pn: PositionedNode = {
          kc,
          x: PAD_X + l * (NODE_W + COL_GAP),
          y: startY + idx * (NODE_H + ROW_GAP),
          layer: l,
        };
        positioned.push(pn);
        byId[kc.id] = pn;
      });
    }
    return { nodes: positioned, nodeById: byId, width: totalW, height: totalH };
  }, [visibleKcs, visibleEdges]);

  const selectedKc = kcMap[selectedKcId] || visibleKcs[0] || ontology.kcs[0];
  const selectedParents = new Set(parentsMap[selectedKc?.id] || []);
  const selectedChildren = new Set(childrenMap[selectedKc?.id] || []);
  const relatedMiscs = selectedKc ? miscByKc[selectedKc.id] || [] : [];
  const ledger = twin?.kc_evidence_ledger ?? {};

  function selectAndFocus(kcId: string) {
    setSelectedKcId(kcId);
    const target = kcMap[kcId];
    if (target && selectedModule !== 'ALL' && target.module !== selectedModule) {
      setSelectedModule(target.module);
    }
  }

  return (
    <div className="space-y-3">
      {/* 顶部章节筛选与缩放条 */}
      <div className="bg-white border border-slate-200/80 rounded-2xl p-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={() => {
              setSelectedModule('ALL');
              setZoom(0.75);
            }}
            className={`text-xs px-2.5 py-1 rounded-lg transition ${
              selectedModule === 'ALL'
                ? 'bg-slate-900 text-white font-medium'
                : 'bg-slate-100 text-slate-600 hover:bg-slate-200/70'
            }`}
          >
            全微积分 ({ontology.kcs.length})
          </button>
          {ontology.modules.map((mod) => (
            <button
              key={mod}
              type="button"
              onClick={() => {
                setSelectedModule(mod);
                setZoom(1);
                const firstInMod = ontology.kcs.find((k) => k.module === mod);
                if (firstInMod) setSelectedKcId(firstInMod.id);
              }}
              className={`text-xs px-2.5 py-1 rounded-lg transition ${
                selectedModule === mod
                  ? 'bg-slate-900 text-white font-medium'
                  : 'bg-slate-100 text-slate-600 hover:bg-slate-200/70'
              }`}
            >
              {mod}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-1 shrink-0">
          <button
            type="button"
            onClick={() => setZoom((z) => Math.max(0.5, Number((z - 0.15).toFixed(2))))}
            className="p-1.5 rounded-lg border border-slate-200 text-slate-600 hover:bg-slate-50"
            title="缩小"
          >
            <ZoomOut className="w-3.5 h-3.5" />
          </button>
          <span className="text-[11px] font-mono text-slate-500 w-10 text-center">
            {Math.round(zoom * 100)}%
          </span>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.min(1.5, Number((z + 0.15).toFixed(2))))}
            className="p-1.5 rounded-lg border border-slate-200 text-slate-600 hover:bg-slate-50"
            title="放大"
          >
            <ZoomIn className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setZoom(selectedModule === 'ALL' ? 0.75 : 1)}
            className="p-1.5 rounded-lg border border-slate-200 text-slate-600 hover:bg-slate-50"
            title="重置缩放"
          >
            <Maximize2 className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* 主体：左 SVG 有向无环图，右选中节点详情与关联误解 */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
        <div className="lg:col-span-8 bg-white border border-slate-200/80 rounded-2xl overflow-hidden flex flex-col">
          <div className="px-4 py-2.5 border-b border-slate-100 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-500">
            <span>点击任意节点查看前置/后继依赖与相关典型误解（从左到右为先修方向）</span>
            <div className="flex items-center gap-3">
              <span className="flex items-center gap-1">
                <span className="w-2 h-2 rounded-full bg-emerald-400" /> 已独立掌握
              </span>
              <span className="flex items-center gap-1">
                <span className="w-2 h-2 rounded-full bg-amber-400" /> 待独立验证
              </span>
              <span className="flex items-center gap-1">
                <span className="w-2 h-2 rounded-full bg-rose-400" /> 薄弱/误区
              </span>
            </div>
          </div>

          <div className="overflow-auto h-[540px] bg-[#fafbfc]">
            <svg
              width={Math.max(640, width * zoom)}
              height={Math.max(460, height * zoom)}
              viewBox={`0 0 ${width} ${height}`}
              className="block"
            >
              <defs>
                <marker id="arrow-default" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="#cbd5e1" />
                </marker>
                <marker id="arrow-prereq" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="#f59e0b" />
                </marker>
                <marker id="arrow-next" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="#10b981" />
                </marker>
              </defs>

              {/* Edges */}
              {visibleEdges.map((e, idx) => {
                const src = nodeById[e.source];
                const dst = nodeById[e.target];
                if (!src || !dst) return null;
                const x1 = src.x + NODE_W;
                const y1 = src.y + NODE_H / 2;
                const x2 = dst.x;
                const y2 = dst.y + NODE_H / 2;
                const dx = Math.max(36, Math.abs(x2 - x1) * 0.45);
                const d = `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`;

                const isPrereqEdge = e.target === selectedKc?.id;
                const isNextEdge = e.source === selectedKc?.id;
                const stroke = isPrereqEdge ? '#f59e0b' : isNextEdge ? '#10b981' : '#cbd5e1';
                const strokeWidth = isPrereqEdge || isNextEdge ? 2.2 : 1.25;
                const opacity = isPrereqEdge || isNextEdge ? 1 : 0.7;
                const marker = isPrereqEdge
                  ? 'url(#arrow-prereq)'
                  : isNextEdge
                  ? 'url(#arrow-next)'
                  : 'url(#arrow-default)';

                return (
                  <path
                    key={`${e.source}-${e.target}-${idx}`}
                    d={d}
                    fill="none"
                    stroke={stroke}
                    strokeWidth={strokeWidth}
                    strokeDasharray={e.relation === 'soft' ? '4 3' : undefined}
                    opacity={opacity}
                    markerEnd={marker}
                  />
                );
              })}

              {/* Nodes */}
              {nodes.map(({ kc, x, y }) => {
                const isSelected = kc.id === selectedKc?.id;
                const isNeighbor = selectedParents.has(kc.id) || selectedChildren.has(kc.id);
                const gate = ledger[kc.id]?.gate_status;
                const c = statusColors(gate, isSelected);
                const miscCount = (miscByKc[kc.id] || []).length;
                const isCrossChapter = selectedModule !== 'ALL' && kc.module !== selectedModule;

                return (
                  <g
                    key={kc.id}
                    transform={`translate(${x}, ${y})`}
                    onClick={() => setSelectedKcId(kc.id)}
                    className="cursor-pointer"
                    opacity={isCrossChapter && !isSelected && !isNeighbor ? 0.65 : 1}
                  >
                    <rect
                      width={NODE_W}
                      height={NODE_H}
                      rx={11}
                      fill={c.fill}
                      stroke={isNeighbor && !isSelected ? (selectedParents.has(kc.id) ? '#f59e0b' : '#10b981') : c.stroke}
                      strokeWidth={isSelected || isNeighbor ? 2 : 1.2}
                    />
                    <text
                      x={12}
                      y={22}
                      fill={c.text}
                      fontSize={12}
                      fontWeight={600}
                    >
                      {kc.name.length > 10 ? `${kc.name.slice(0, 10)}…` : kc.name}
                    </text>
                    <text
                      x={12}
                      y={40}
                      fill={c.sub}
                      fontSize={10}
                    >
                      {isCrossChapter ? `前置·${kc.module.slice(0, 5)}` : c.badge}
                      {miscCount > 0 ? ` · ${miscCount}个误解` : ''}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>
        </div>

        {/* 右侧：选中知识点详情与相关典型误解 */}
        <div className="lg:col-span-4 bg-white border border-slate-200/80 rounded-2xl p-4 space-y-4 h-[584px] overflow-y-auto">
          {selectedKc ? (
            <>
              <div className="space-y-1.5 pb-3 border-b border-slate-100">
                <div className="flex items-start justify-between gap-2">
                  <h3 className="text-sm font-semibold text-slate-900">{selectedKc.name}</h3>
                  <span className="text-[10px] px-2 py-0.5 rounded-full bg-slate-100 text-slate-600 shrink-0">
                    {selectedKc.module}
                  </span>
                </div>
                <p className="text-xs text-slate-600 leading-relaxed">{selectedKc.description}</p>
                {selectedKc.authority_sources && selectedKc.authority_sources.length > 0 && (
                  <div className="flex flex-wrap gap-1 pt-1">
                    {selectedKc.authority_sources.map((src) => (
                      <span
                        key={src}
                        className="text-[10px] px-1.5 py-0.5 rounded bg-slate-50 text-slate-500 border border-slate-200/70"
                      >
                        {src}
                      </span>
                    ))}
                  </div>
                )}
              </div>

              {/* 前置依赖与后续进阶 */}
              <div className="grid grid-cols-1 gap-2.5 text-xs">
                <div className="bg-amber-50/50 border border-amber-200/60 rounded-xl p-2.5 space-y-1.5">
                  <div className="flex items-center gap-1 text-[11px] font-medium text-amber-800">
                    <ArrowLeft className="w-3.5 h-3.5" /> 先修前置（{selectedParents.size}）
                  </div>
                  {selectedParents.size === 0 ? (
                    <div className="text-[11px] text-slate-400">基础起点知识点，无强先修依赖</div>
                  ) : (
                    <div className="flex flex-wrap gap-1.5">
                      {Array.from(selectedParents).map((pid) => (
                        <button
                          key={pid}
                          type="button"
                          onClick={() => selectAndFocus(pid)}
                          className="text-[11px] px-2 py-0.5 rounded-md bg-white border border-amber-200 text-amber-900 hover:bg-amber-100/60 transition"
                        >
                          {kcMap[pid]?.name ?? pid}
                        </button>
                      ))}
                    </div>
                  )}
                </div>

                <div className="bg-emerald-50/50 border border-emerald-200/60 rounded-xl p-2.5 space-y-1.5">
                  <div className="flex items-center gap-1 text-[11px] font-medium text-emerald-800">
                    <ArrowRight className="w-3.5 h-3.5" /> 后续进阶（{selectedChildren.size}）
                  </div>
                  {selectedChildren.size === 0 ? (
                    <div className="text-[11px] text-slate-400">当前章节综合终点知识点</div>
                  ) : (
                    <div className="flex flex-wrap gap-1.5">
                      {Array.from(selectedChildren).map((cid) => (
                        <button
                          key={cid}
                          type="button"
                          onClick={() => selectAndFocus(cid)}
                          className="text-[11px] px-2 py-0.5 rounded-md bg-white border border-emerald-200 text-emerald-900 hover:bg-emerald-100/60 transition"
                        >
                          {kcMap[cid]?.name ?? cid}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              </div>

              {/* 该知识点相关的典型误解 */}
              <div className="space-y-2 pt-2 border-t border-slate-100">
                <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-800">
                  <AlertTriangle className="w-3.5 h-3.5 text-amber-500" />
                  <span>相关典型误解（{relatedMiscs.length}）</span>
                </div>
                {relatedMiscs.length === 0 ? (
                  <div className="text-xs text-slate-400 bg-slate-50 rounded-xl p-3">
                    该知识点暂无预设典型误解条目。
                  </div>
                ) : (
                  <div className="space-y-2">
                    {relatedMiscs.map((m) => (
                      <div
                        key={m.id}
                        className="rounded-xl border border-slate-200/80 bg-slate-50/60 p-3 space-y-1 text-xs"
                      >
                        <div className="font-semibold text-slate-800">{m.name}</div>
                        <div className="text-[11px] text-slate-600">
                          <span className="font-medium text-slate-700">常见表现：</span>
                          {m.error_manifestation}
                        </div>
                        <div className="text-[11px] text-slate-600">
                          <span className="font-medium text-slate-700">根因：</span>
                          {m.root_cause}
                        </div>
                        <div className="text-[11px] text-emerald-700 bg-emerald-50/70 border border-emerald-200/60 rounded-lg px-2 py-1 mt-1">
                          <span className="font-medium">纠偏思路：</span>
                          {m.remediation_hint}
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </>
          ) : (
            <div className="text-xs text-slate-400 py-8 text-center">点击左侧图谱中的任意节点查看详情。</div>
          )}
        </div>
      </div>
    </div>
  );
}
