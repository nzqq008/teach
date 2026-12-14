import { useEffect, useState } from 'react';
import { Clock, FlaskConical, History, LineChart as LineIcon, Play, RefreshCw, Sliders, Swords, Trash2, Upload } from 'lucide-react';
import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { api } from '../api';
import type { ExperimentSummary, MaterialComparisonReport, StudentArchetype, TeachingMaterial } from '../types';

const ABLATION_VARIANTS = [
  { id: 'full_evi', label: '完整版 (EVI主动探测)', desc: '相邻章节受限EVI + 先修DAG + 课后转移' },
  { id: 'with_micro_ex', label: '对话内嵌微练习闭环', desc: '对话中自动出题 + 客观硬证据区分误解' },
  { id: 'prompt_probe', label: '纯Prompt探测', desc: '仅提示词顺口问关联（检验EVI算法必要性）' },
  { id: 'no_probe', label: '无主动探测', desc: '纯被动回答学生提问' },
  { id: 'no_dag', label: '去DAG传播', desc: '关闭先修图谱传播（消融）' },
  { id: 'no_post_teach', label: '去课后加分', desc: '关闭课后乐观转移预测（消融）' },
];

const FOCUS_MODULE_OPTIONS = [
  { value: '', label: '全书自然对话（默认）' },
  { value: '一元函数积分学', label: '局部压力测试：仅聚焦「一元函数积分学」' },
  { value: '极限与连续', label: '局部压力测试：仅聚焦「极限与连续」' },
  { value: '导数与微分', label: '局部压力测试：仅聚焦「导数与微分」' },
  { value: '微分中值定理与导数应用', label: '局部压力测试：仅聚焦「中值定理与导数应用」' },
  { value: '无穷级数', label: '局部压力测试：仅聚焦「无穷级数」' },
];

const LINE_COLORS = ['#4f46e5', '#10b981', '#f59e0b', '#ec4899', '#06b6d4'];

interface Props {
  materials: TeachingMaterial[];
  archetypes: StudentArchetype[];
  onMaterialsRefresh: () => void;
}

function formatTime(iso?: string): string {
  if (!iso) return '';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso.slice(0, 16).replace('T', ' ');
  return d.toLocaleString('zh-CN', { month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit' });
}

export function MaterialCompare({ materials, archetypes, onMaterialsRefresh }: Props) {
  const [selectedMats, setSelectedMats] = useState<string[]>(materials.slice(0, 3).map((m) => m.id));
  const [selectedStus, setSelectedStus] = useState<string[]>(archetypes.slice(0, 2).map((a) => a.id));
  const [selectedVariants, setSelectedVariants] = useState<string[]>(['full_evi', 'prompt_probe', 'no_probe', 'no_dag']);
  const [focusModule, setFocusModule] = useState<string>('');
  const [curveMetric, setCurveMetric] = useState<'score_err' | 'mae'>('score_err');
  const [turns, setTurns] = useState(4);
  const [loading, setLoading] = useState(false);
  const [experiments, setExperiments] = useState<ExperimentSummary[]>([]);
  const [activeRunId, setActiveRunId] = useState<string | null>(null);
  const [report, setReport] = useState<MaterialComparisonReport | null>(null);
  const [loadingReport, setLoadingReport] = useState(false);
  const [reevaluating, setReevaluating] = useState(false);
  const [compilingMatId, setCompilingMatId] = useState<string | null>(null);
  const [uploadMsg, setUploadMsg] = useState('');
  const [error, setError] = useState('');

  async function refreshExperiments(selectId?: string) {
    try {
      const list = await api.listExperiments();
      setExperiments(list);
      const target = selectId ?? activeRunId ?? list[0]?.run_id ?? null;
      if (target && list.some((x) => x.run_id === target)) {
        await selectExperiment(target);
      } else if (list.length === 0) {
        setActiveRunId(null);
        setReport(null);
      }
    } catch {
      // ignore initial load error
    }
  }

  async function selectExperiment(runId: string) {
    setActiveRunId(runId);
    setLoadingReport(true);
    try {
      const rep = await api.getExperiment(runId);
      setReport(rep);
    } catch (e: any) {
      setError(e?.message || '读取历史实验失败');
    } finally {
      setLoadingReport(false);
    }
  }

  async function handleDeleteExperiment(e: React.MouseEvent, runId: string) {
    e.stopPropagation();
    try {
      await api.deleteExperiment(runId);
      const nextList = experiments.filter((x) => x.run_id !== runId);
      setExperiments(nextList);
      if (activeRunId === runId) {
        if (nextList[0]) {
          await selectExperiment(nextList[0].run_id);
        } else {
          setActiveRunId(null);
          setReport(null);
        }
      }
    } catch (err: any) {
      setError(err?.message || '删除实验记录失败');
    }
  }

  async function handleReevaluate(runId: string) {
    setReevaluating(true);
    setError('');
    try {
      const updated = await api.reevaluateExperiment(runId);
      setReport(updated);
      const list = await api.listExperiments();
      setExperiments(list);
    } catch (err: any) {
      setError(err?.message || '补跑方式 B 与真实考卷失败');
    } finally {
      setReevaluating(false);
    }
  }

  useEffect(() => {
    refreshExperiments();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const toggle = (list: string[], setList: (v: string[]) => void, id: string) => {
    setList(list.includes(id) ? list.filter((x) => x !== id) : [...list, id]);
  };

  async function runCompare() {
    if (selectedMats.length === 0 || selectedStus.length === 0) return;
    setLoading(true);
    setError('');
    try {
      const res = await api.compareMaterials({
        material_ids: selectedMats,
        archetype_ids: selectedStus,
        turns,
      });
      setReport(res);
      setActiveRunId(res.run_id);
      const list = await api.listExperiments();
      setExperiments(list);
    } catch (e: any) {
      setError(e?.message || '教学材料对比实验失败');
    } finally {
      setLoading(false);
    }
  }

  async function runDeepTutorPK() {
    if (selectedMats.length === 0 || selectedStus.length === 0) return;
    setLoading(true);
    setError('');
    try {
      const res = await api.compareDeepTutor({
        material_id: selectedMats[0],
        archetype_ids: selectedStus,
        turns,
      });
      setReport(res);
      setActiveRunId(res.run_id);
      const list = await api.listExperiments();
      setExperiments(list);
    } catch (e: any) {
      setError(e?.message || 'PK DeepTutor 对照实验失败');
    } finally {
      setLoading(false);
    }
  }

  async function runAblationStudy() {
    if (selectedMats.length === 0 || selectedStus.length === 0 || selectedVariants.length === 0) return;
    setLoading(true);
    setError('');
    try {
      const res = await api.runAblation({
        material_id: selectedMats[0],
        archetype_ids: selectedStus,
        turns,
        variants: selectedVariants,
        focus_module: focusModule || null,
      });
      setReport(res);
      setActiveRunId(res.run_id);
      const list = await api.listExperiments();
      setExperiments(list);
    } catch (e: any) {
      setError(e?.message || '消融与基线对照实验失败');
    } finally {
      setLoading(false);
    }
  }

  async function handleCompileMaterial(e: React.MouseEvent, matId: string) {
    e.preventDefault();
    e.stopPropagation();
    setCompilingMatId(matId);
    setUploadMsg('正在使用 AI 离线提炼教材定理、例题与反例案例并缓存…');
    try {
      const updated = await api.compileMaterial(matId);
      setUploadMsg(`已完成案例编译：${updated.name}（共 ${updated.sections.length} 个结构化案例单元，已永久缓存）`);
      onMaterialsRefresh();
    } catch (err: any) {
      setUploadMsg(`案例编译失败：${err?.message}`);
    } finally {
      setCompilingMatId(null);
    }
  }

  async function handleCompileCourse(e: React.MouseEvent, matId: string, matName: string) {
    e.preventDefault();
    e.stopPropagation();
    setCompilingMatId(matId);
    setUploadMsg(`正在从《${matName}》自动提取知识点 DAG 与误区库并打包为标准课程包…`);
    try {
      const meta = await api.compileMaterialToCourse(matId, { course_name: `${matName} · 课程包`, subject: matName });
      setUploadMsg(`已生成课程包「${meta.name}」：${meta.module_count} 章 · ${meta.kc_count} 考点 · ${meta.misconception_count} 误区（已存至 backend/courses/${meta.id}.json）`);
    } catch (err: any) {
      setUploadMsg(`生成课程包失败：${err?.message}`);
    } finally {
      setCompilingMatId(null);
    }
  }

  async function handleFileUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadMsg('正在上传解析教案…');
    try {
      const added = await api.uploadMaterialFile(file, '自定义教案');
      setUploadMsg(`已导入自定义教案：${added.name}`);
      onMaterialsRefresh();
    } catch (err: any) {
      setUploadMsg(`上传失败：${err?.message}`);
    }
  }

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* 实验配置卡片 */}
        <div className="lg:col-span-8 bg-white border border-slate-200 rounded-2xl p-4 shadow-sm space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-base font-semibold text-slate-800 flex items-center gap-2">
                <FlaskConical className="w-5 h-5 text-indigo-600" />
                可插拔教学材料受控对比实验
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                固定同一批初始模拟学生（P*_0）与同一套 100 分微积分试卷，仅替换教师讲义，比较真实提分与认知预测精度。
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <button
                onClick={runDeepTutorPK}
                disabled={loading || selectedMats.length === 0 || selectedStus.length === 0}
                title="使用当前勾选的第 1 份材料与固定学生队列，同模型头对头 PK DeepTutor 基线"
                className="px-3.5 py-2 rounded-xl bg-emerald-600 text-white text-xs font-medium hover:bg-emerald-700 disabled:opacity-50 flex items-center gap-1.5"
              >
                <Swords className="w-3.5 h-3.5" /> {loading ? '运行中…' : 'PK DeepTutor 基线'}
              </button>
              <button
                onClick={runCompare}
                disabled={loading || selectedMats.length === 0 || selectedStus.length === 0}
                className="px-4 py-2 rounded-xl bg-indigo-600 text-white text-xs font-medium hover:bg-indigo-700 disabled:opacity-50 flex items-center gap-1.5"
              >
                <Play className="w-3.5 h-3.5" /> {loading ? '实验运行中…' : '运行材料对比'}
              </button>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
            <div className="space-y-2">
              <div className="font-semibold text-slate-700">1. 选择参与对比的教学材料</div>
              {materials.map((m) => (
                <label key={m.id} className="flex items-start gap-2 p-2 rounded-xl border border-slate-200 bg-slate-50/50 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={selectedMats.includes(m.id)}
                    onChange={() => toggle(selectedMats, setSelectedMats, m.id)}
                    className="mt-0.5"
                  />
                  <div className="flex-1 min-w-0">
                    <div className="flex items-center justify-between gap-2">
                      <div className="font-medium text-slate-800 truncate">{m.name}</div>
                      {m.is_custom && (
                        <div className="flex items-center gap-1 shrink-0">
                          <button
                            type="button"
                            disabled={compilingMatId === m.id}
                            onClick={(e) => handleCompileMaterial(e, m.id)}
                            className="text-[10px] px-2 py-0.5 rounded-md bg-indigo-50 text-indigo-700 border border-indigo-200 hover:bg-indigo-100 disabled:opacity-50"
                          >
                            {compilingMatId === m.id ? '处理中…' : 'AI 编译案例'}
                          </button>
                          <button
                            type="button"
                            disabled={compilingMatId === m.id}
                            onClick={(e) => handleCompileCourse(e, m.id, m.name)}
                            className="text-[10px] px-2 py-0.5 rounded-md bg-emerald-50 text-emerald-700 border border-emerald-200 hover:bg-emerald-100 disabled:opacity-50"
                          >
                            生成课程包
                          </button>
                        </div>
                      )}
                    </div>
                    <div className="text-[11px] text-slate-500">{m.style} · {m.sections.length} 单元 · {m.description}</div>
                  </div>
                </label>
              ))}
            </div>

            <div className="space-y-2">
              <div className="font-semibold text-slate-700">2. 选择固定模拟学生队列与教学轮次</div>
              {archetypes.map((a) => (
                <label key={a.id} className="flex items-start gap-2 p-2 rounded-xl border border-slate-200 bg-slate-50/50 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={selectedStus.includes(a.id)}
                    onChange={() => toggle(selectedStus, setSelectedStus, a.id)}
                    className="mt-0.5"
                  />
                  <div>
                    <div className="font-medium text-slate-800">{a.name}</div>
                    <div className="text-[11px] text-slate-500">{a.tagline}</div>
                  </div>
                </label>
              ))}
              <div className="flex flex-wrap items-center gap-2 pt-1">
                <span className="text-slate-600">每组对话轮次（1–30）：</span>
                <input
                  type="number"
                  min={1}
                  max={30}
                  value={turns}
                  onChange={(e) => setTurns(Math.max(1, Math.min(30, Number(e.target.value) || 1)))}
                  className="w-16 border border-slate-200 rounded-lg px-2 py-1 bg-white font-mono text-center"
                />
                <div className="flex items-center gap-1">
                  {[4, 8, 15, 30].map((n) => (
                    <button
                      key={n}
                      type="button"
                      onClick={() => setTurns(n)}
                      className={`px-2 py-0.5 rounded-md border text-[11px] transition ${
                        turns === n
                          ? 'bg-indigo-600 text-white border-indigo-600'
                          : 'bg-white text-slate-600 border-slate-200 hover:border-indigo-300'
                      }`}
                    >
                      {n}轮
                    </button>
                  ))}
                </div>
              </div>
            </div>
          </div>

          {/* 策略消融与预测基线对照模块 */}
          <div className="pt-3 border-t border-slate-100 space-y-2.5 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <div className="font-semibold text-slate-800 flex items-center gap-1.5">
                  <Sliders className="w-3.5 h-3.5 text-violet-600" />
                  3. 科研消融与基线对照实验（同步评测纯 LLM 直猜基线 + LOSO 参数校准 + 逐轮收敛曲线）
                </div>
                <div className="text-[11px] text-slate-500">
                  固定勾选的第 1 份教案与学生队列，对比不同主动探测策略与认知追踪组件消融，并输出数据拟合校准结果。
                </div>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <select
                  value={focusModule}
                  onChange={(e) => setFocusModule(e.target.value)}
                  className="text-xs border border-violet-200 rounded-xl px-2.5 py-2 bg-violet-50/40 text-slate-700"
                  title="模拟学生只围绕单一章节连续追问十几轮后突然考全卷的局部观测压力测试"
                >
                  {FOCUS_MODULE_OPTIONS.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  onClick={runAblationStudy}
                  disabled={loading || selectedMats.length === 0 || selectedStus.length === 0 || selectedVariants.length === 0}
                  className="px-3.5 py-2 rounded-xl bg-violet-600 text-white text-xs font-medium hover:bg-violet-700 disabled:opacity-50 flex items-center gap-1.5 shrink-0"
                >
                  <Sliders className="w-3.5 h-3.5" /> {loading ? '运行中…' : '运行消融与基线对照'}
                </button>
              </div>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2">
              {ABLATION_VARIANTS.map((v) => (
                <label
                  key={v.id}
                  className={`flex items-start gap-1.5 p-2 rounded-xl border cursor-pointer transition ${
                    selectedVariants.includes(v.id)
                      ? 'border-violet-300 bg-violet-50/50'
                      : 'border-slate-200 bg-slate-50/40'
                  }`}
                >
                  <input
                    type="checkbox"
                    checked={selectedVariants.includes(v.id)}
                    onChange={() => toggle(selectedVariants, setSelectedVariants, v.id)}
                    className="mt-0.5"
                  />
                  <div className="min-w-0">
                    <div className="font-medium text-slate-800 text-[11px]">{v.label}</div>
                    <div className="text-[10px] text-slate-500 leading-snug">{v.desc}</div>
                  </div>
                </label>
              ))}
            </div>
          </div>
        </div>

        {/* 自定义教案上传卡片 */}
        <div className="lg:col-span-4 bg-white border border-slate-200 rounded-2xl p-4 shadow-sm flex flex-col justify-between gap-3">
          <div>
            <h3 className="text-sm font-semibold text-slate-800 flex items-center gap-1.5">
              <Upload className="w-4 h-4 text-indigo-600" /> 上传自定义教师教案
            </h3>
            <p className="text-xs text-slate-500 mt-1 leading-relaxed">
              支持导入老师自己的 `.md`、`.txt` 或 `.pdf` 微积分讲义，系统会自动切片并注册到教学材料库中，立刻可用于课堂教学与对比实验。
            </p>
          </div>
          <label className="border-2 border-dashed border-indigo-200 hover:border-indigo-400 rounded-xl p-5 text-center cursor-pointer bg-indigo-50/40 transition">
            <input type="file" accept=".md,.txt,.pdf" onChange={handleFileUpload} className="hidden" />
            <div className="text-xs font-medium text-indigo-700">点击选择 MD / TXT / PDF 教案文件</div>
            <div className="text-[11px] text-slate-400 mt-1">上传后自动加入左侧对比列表</div>
          </label>
          {uploadMsg && <div className="text-xs text-emerald-700 bg-emerald-50 border border-emerald-200 rounded-lg px-3 py-2">{uploadMsg}</div>}
        </div>
      </div>

      {error && <div className="bg-rose-50 border border-rose-200 text-rose-700 text-xs rounded-xl px-4 py-2.5">{error}</div>}

      {/* 历史实验列表（按每次实验区分） */}
      <div className="bg-white border border-slate-200 rounded-2xl p-4 shadow-sm space-y-3">
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-semibold text-slate-800 flex items-center gap-1.5">
            <History className="w-4 h-4 text-indigo-600" />
            历史实验记录（共 {experiments.length} 次）
          </h3>
          <span className="text-[11px] text-slate-400">点击任意一次实验可切换下方完整对比结果</span>
        </div>

        {experiments.length === 0 ? (
          <div className="text-xs text-slate-400 bg-slate-50 border border-dashed border-slate-200 rounded-xl py-6 text-center">
            暂无已保存的对比实验记录。点击上方「运行受控对比」后，每次实验结果都会自动按次归档到这里。
          </div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-2.5">
            {experiments.map((exp, idx) => {
              const isActive = exp.run_id === activeRunId;
              const expNo = experiments.length - idx;
              return (
                <div
                  key={exp.run_id}
                  onClick={() => selectExperiment(exp.run_id)}
                  className={`p-3 rounded-xl border cursor-pointer transition flex flex-col justify-between gap-1.5 ${
                    isActive
                      ? 'border-indigo-500 bg-indigo-50/60 ring-1 ring-indigo-200'
                      : 'border-slate-200 bg-slate-50/40 hover:border-indigo-300 hover:bg-white'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-1.5 min-w-0">
                      <span className={`text-[11px] font-semibold px-1.5 py-0.5 rounded-md ${
                        isActive ? 'bg-indigo-600 text-white' : 'bg-slate-200 text-slate-700'
                      }`}>
                        实验 #{expNo}
                      </span>
                      <span className="text-xs font-mono text-slate-600 truncate">{exp.run_id}</span>
                    </div>
                    <button
                      type="button"
                      title="删除此实验记录"
                      onClick={(e) => handleDeleteExperiment(e, exp.run_id)}
                      className="text-slate-400 hover:text-rose-600 p-1 rounded"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                  <div className="text-[11px] text-slate-600">
                    {exp.material_count} 份材料 × {exp.student_count} 名学生 × {exp.turns_per_session} 轮（{exp.entry_count} 组）
                  </div>
                  <div className="flex items-center justify-between text-[11px] text-slate-400">
                    <span className="flex items-center gap-1">
                      <Clock className="w-3 h-3" /> {formatTime(exp.created_at)}
                    </span>
                    {exp.note && <span className="text-amber-600 font-medium">历史恢复</span>}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* 当前选中实验的对比结果 */}
      {loadingReport && (
        <div className="bg-white border border-slate-200 rounded-2xl p-6 text-center text-xs text-slate-500">
          正在加载实验结果…
        </div>
      )}
      {!loadingReport && report && (() => {
        const n = Math.max(1, report.entries.length);
        const hasModeB = report.entries.some((e) => e.mode_b_predicted_score > 0 || e.mode_b_abs_error > 0);
        const hasDirect = report.entries.some((e) => (e.direct_llm_predicted_score ?? 0) > 0);
        const avgErrA = Number((report.entries.reduce((s, e) => s + e.mode_a_abs_error, 0) / n).toFixed(2));
        const avgErrB = Number((report.entries.reduce((s, e) => s + e.mode_b_abs_error, 0) / n).toFixed(2));
        const avgErrDirect = Number(
          (report.entries.reduce((s, e) => s + (e.direct_llm_abs_error ?? 0), 0) / n).toFixed(2)
        );
        const aWins = report.entries.filter((e) => e.mode_a_abs_error < e.mode_b_abs_error).length;
        const bWins = report.entries.filter((e) => e.mode_b_abs_error < e.mode_a_abs_error).length;
        const canReeval = report.entries.some((e) => Boolean(e.session_id));
        const curveKeys = report.convergence_curves?.length
          ? Object.keys(report.convergence_curves[0]).filter((k) => k.endsWith(`_${curveMetric}`))
          : [];
        return (
        <div className="space-y-4">
          <div className="bg-white border border-slate-200 rounded-2xl p-4 shadow-sm space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="text-xs font-semibold text-slate-800">
                当前查看：<span className="font-mono text-indigo-700">{report.run_id}</span>
                <span className="text-slate-400 font-normal ml-2">
                  每组 {report.turns_per_session} 轮 · {report.entries.length} 条样本
                  {report.created_at ? ` · ${formatTime(report.created_at)}` : ''}
                </span>
              </div>
              {canReeval && (
                <button
                  type="button"
                  disabled={reevaluating}
                  onClick={() => handleReevaluate(report.run_id)}
                  className="px-3 py-1.5 rounded-lg bg-emerald-600 text-white text-[11px] font-medium hover:bg-emerald-700 disabled:opacity-50 flex items-center gap-1.5"
                >
                  <RefreshCw className={`w-3.5 h-3.5 ${reevaluating ? 'animate-spin' : ''}`} />
                  {reevaluating ? '正在并发补跑方式 A/B 与真实考卷…' : hasModeB ? '重跑 A/B 盲测考卷' : '补跑方式 B 与真实考卷'}
                </button>
              )}
            </div>
            {report.note && (
              <div className="text-[11px] text-amber-800 bg-amber-50 border border-amber-200 rounded-lg px-3 py-2">
                {report.note}
              </div>
            )}

            {/* 方式 A vs 方式 B vs 纯 LLM 直猜 预测精度直接对比 */}
            <div className={`grid grid-cols-1 ${hasDirect ? 'md:grid-cols-4' : 'md:grid-cols-3'} gap-2.5 text-xs`}>
              <div className="rounded-xl border border-indigo-100 bg-indigo-50/40 p-3">
                <div className="text-[11px] text-indigo-700 font-medium">方式 A（概率公式预测）平均误差</div>
                <div className="text-lg font-bold font-mono text-indigo-900 mt-0.5">{avgErrA} 分</div>
                <div className="text-[11px] text-slate-500 mt-0.5">基于 Q-Matrix + DINA 不确定度衰减</div>
              </div>
              <div className="rounded-xl border border-emerald-100 bg-emerald-50/40 p-3">
                <div className="text-[11px] text-emerald-700 font-medium">方式 B（代理孪生做题）平均误差</div>
                <div className="text-lg font-bold font-mono text-emerald-900 mt-0.5">
                  {hasModeB ? `${avgErrB} 分` : '未补跑'}
                </div>
                <div className="text-[11px] text-slate-500 mt-0.5">
                  {hasModeB ? '基于认知画像代理模拟答 20 题' : '点击右上角按钮即可基于历史对话补跑'}
                </div>
              </div>
              {hasDirect && (
                <div className="rounded-xl border border-violet-100 bg-violet-50/40 p-3">
                  <div className="text-[11px] text-violet-700 font-medium">纯 LLM 直猜基线平均误差</div>
                  <div className="text-lg font-bold font-mono text-violet-900 mt-0.5">{avgErrDirect} 分</div>
                  <div className="text-[11px] text-slate-500 mt-0.5">无贝叶斯/无图谱，仅凭对话直接估分</div>
                </div>
              )}
              <div className="rounded-xl border border-slate-200 bg-slate-50/60 p-3">
                <div className="text-[11px] text-slate-600 font-medium">本实验预测精度对比结论</div>
                <div className="text-sm font-bold text-slate-800 mt-1">
                  {!hasModeB
                    ? '待补跑方式 B 后对比'
                    : avgErrA < avgErrB
                    ? `方式 A 更准（低 ${(avgErrB - avgErrA).toFixed(2)} 分）`
                    : avgErrB < avgErrA
                    ? `方式 B 更准（低 ${(avgErrA - avgErrB).toFixed(2)} 分）`
                    : '方式 A 与方式 B 持平'}
                </div>
                {hasModeB && (
                  <div className="text-[11px] text-slate-500 mt-0.5">
                    逐组对比：A 胜 {aWins} 组 · B 胜 {bWins} 组
                    {hasDirect ? ` · A 比直猜${avgErrA <= avgErrDirect ? '低' : '高'} ${Math.abs(avgErrDirect - avgErrA).toFixed(2)} 分` : ''}
                  </div>
                )}
              </div>
            </div>

            {/* LOSO 留一交叉验证数据校准结果 */}
            {report.calibration_summary && (
              <div className="rounded-xl border border-amber-200 bg-amber-50/40 p-3 text-xs space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="font-semibold text-amber-900">
                    Mode A 参数数据校准（LOSO 留一交叉验证 · {report.calibration_summary.sample_sessions} 组会话 / {report.calibration_summary.sample_items} 题次样本）
                  </div>
                  {report.calibration_summary.available && (
                    <span className="text-[11px] px-2 py-0.5 rounded-full bg-white border border-amber-200 text-amber-800 font-mono">
                      硬编码 MAE {report.calibration_summary.raw_mode_a_mae} 分 → 数据校准 MAE {report.calibration_summary.calibrated_mode_a_mae} 分
                      （{(report.calibration_summary.mae_improvement ?? 0) >= 0 ? `降低 ${report.calibration_summary.mae_improvement}` : `上升 ${Math.abs(report.calibration_summary.mae_improvement ?? 0)}`} 分）
                    </span>
                  )}
                </div>
                {report.calibration_summary.available && report.calibration_summary.learned_weights ? (
                  <div className="flex flex-wrap items-center gap-3 text-[11px] text-slate-700 font-mono">
                    <span>Brier: {report.calibration_summary.raw_brier} → {report.calibration_summary.calibrated_brier}</span>
                    <span>拟合权重:</span>
                    <span>截距={report.calibration_summary.learned_weights.intercept}</span>
                    <span>掌握度={report.calibration_summary.learned_weights.kc_readiness}</span>
                    <span>题目难度={report.calibration_summary.learned_weights.item_difficulty}</span>
                    <span>误解陷阱={report.calibration_summary.learned_weights.misconception_trap}</span>
                  </div>
                ) : (
                  <div className="text-[11px] text-amber-800">{report.calibration_summary.note}</div>
                )}
              </div>
            )}

            {/* 逐轮认知误差收敛曲线 */}
            {curveKeys.length > 0 && report.convergence_curves && (
              <div className="space-y-2 pt-1">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="text-xs font-semibold text-slate-700 flex items-center gap-1.5">
                    <LineIcon className="w-4 h-4 text-violet-600" />
                    逐轮误差收敛曲线（观察对话轮数增加时的收敛速度）
                  </div>
                  <div className="flex items-center gap-1 text-[11px]">
                    <button
                      type="button"
                      onClick={() => setCurveMetric('score_err')}
                      className={`px-2 py-0.5 rounded-md border ${
                        curveMetric === 'score_err' ? 'bg-violet-600 text-white border-violet-600' : 'bg-white text-slate-600 border-slate-200'
                      }`}
                    >
                      预测分误差
                    </button>
                    <button
                      type="button"
                      onClick={() => setCurveMetric('mae')}
                      className={`px-2 py-0.5 rounded-md border ${
                        curveMetric === 'mae' ? 'bg-violet-600 text-white border-violet-600' : 'bg-white text-slate-600 border-slate-200'
                      }`}
                    >
                      画像 MAE
                    </button>
                  </div>
                </div>
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={report.convergence_curves}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="turn" tick={{ fontSize: 11 }} tickFormatter={(v) => `T${v}`} />
                      <YAxis tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      {curveKeys.map((key, idx) => (
                        <Line
                          key={key}
                          type="monotone"
                          dataKey={key}
                          name={key.replace(`_${curveMetric}`, '')}
                          stroke={LINE_COLORS[idx % LINE_COLORS.length]}
                          strokeWidth={2}
                          dot={{ r: 3 }}
                        />
                      ))}
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            )}

            <div className="text-xs font-semibold text-slate-700">各组综合效果对比（平均后测分 vs 提分 vs 预测误差）</div>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={report.material_summaries}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="material_style" tick={{ fontSize: 12 }} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Bar dataKey="avg_posttest_score" name="平均后测分" fill="#10b981" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="avg_learning_gain" name="平均提分" fill="#4f46e5" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="avg_mode_a_error" name="方式A平均误差" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="avg_mode_b_error" name="方式B平均误差" fill="#ec4899" radius={[4, 4, 0, 0]} />
                  {hasDirect && (
                    <Bar dataKey="avg_direct_llm_error" name="纯LLM直猜误差" fill="#7c3aed" radius={[4, 4, 0, 0]} />
                  )}
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="bg-white border border-slate-200 rounded-2xl p-4 shadow-sm overflow-x-auto">
            <div className="text-xs font-semibold text-slate-700 mb-2">分学生受控实验明细</div>
            <table className="w-full text-xs text-left border-collapse">
              <thead>
                <tr className="bg-slate-50 text-slate-600 border-b border-slate-200">
                  <th className="p-2">实验组 / 材料</th><th className="p-2">模拟学生</th><th className="p-2">前测分</th>
                  <th className="p-2">后测分</th><th className="p-2">提分</th><th className="p-2">画像 MAE</th>
                  <th className="p-2">误区 F1</th><th className="p-2">方式A预测(误差)</th><th className="p-2">方式B预测(误差)</th>
                  {hasDirect && <th className="p-2">纯LLM直猜(误差)</th>}
                </tr>
              </thead>
              <tbody>
                {report.entries.map((e, i) => {
                  const noModeB = Boolean(report.note) && e.mode_b_predicted_score === 0 && e.mode_b_abs_error === 0;
                  return (
                    <tr key={i} className="border-b border-slate-100">
                      <td className="p-2 font-medium text-slate-800">{e.material_name}</td>
                      <td className="p-2 text-slate-600">{e.student_name}</td>
                      <td className="p-2 font-mono">{e.pretest_score}</td>
                      <td className="p-2 font-mono font-semibold text-slate-900">{e.posttest_true_score}</td>
                      <td className="p-2 font-mono text-emerald-600">{e.learning_gain >= 0 ? `+${e.learning_gain}` : e.learning_gain}</td>
                      <td className="p-2 font-mono">{e.mastery_mae}</td>
                      <td className="p-2 font-mono">{e.misconception_f1}</td>
                      <td className="p-2 font-mono text-indigo-700">{e.mode_a_predicted_score} ({e.mode_a_abs_error})</td>
                      <td className="p-2 font-mono text-emerald-700">
                        {noModeB ? <span className="text-slate-400">—</span> : `${e.mode_b_predicted_score} (${e.mode_b_abs_error})`}
                      </td>
                      {hasDirect && (
                        <td className="p-2 font-mono text-violet-700">
                          {e.direct_llm_predicted_score ?? 0} ({e.direct_llm_abs_error ?? 0})
                        </td>
                      )}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
        );
      })()}
    </div>
  );
}
