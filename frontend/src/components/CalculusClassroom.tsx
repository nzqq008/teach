import { useEffect, useRef, useState } from 'react';
import { BookOpen, Bot, CheckCircle2, FastForward, History, Play, RefreshCw, Send, Sparkles, User, UserPlus, ArrowRight, XCircle } from 'lucide-react';
import { api } from '../api';
import type {
  CalculusOntology,
  ChatMessage,
  StudentArchetype,
  TeachingMaterial,
  TeachingSessionPublic,
} from '../types';
import { CognitiveTwinPanel } from './CognitiveTwinPanel';
import { MarkdownView } from './MarkdownView';
import { StudentProfileModal } from './StudentProfileModal';

interface Props {
  ontology: CalculusOntology;
  archetypes: StudentArchetype[];
  materials: TeachingMaterial[];
  session: TeachingSessionPublic | null;
  onSessionChange: (s: TeachingSessionPublic) => void;
  onArchetypesRefresh: () => Promise<void>;
  onGoToExam: () => void;
}

const HUMAN_STARTERS = [
  '老师，计算 $\\lim_{x \\to 0} \\frac{\\tan x - \\sin x}{x^3}$ 时我直接把 $\\tan x$ 和 $\\sin x$ 都换成 $x$ 算出 $0$，错在哪了？',
  '为什么 $f\'(x_0)=0$ 不一定是极值点，$f\'\'(x_0)=0$ 也不一定是拐点？',
  '变上限积分 $\\int_0^{x^2} \\sin t \\,\\mathrm{d}t$ 求导为什么还要乘以 $2x$？',
];

export function CalculusClassroom({
  ontology,
  archetypes,
  materials,
  session,
  onSessionChange,
  onArchetypesRefresh,
  onGoToExam,
}: Props) {
  const [mode, setMode] = useState<'simulated' | 'human'>(session?.mode || 'simulated');
  const [archetypeId, setArchetypeId] = useState(session?.archetype_id || archetypes[0]?.id || 'stu_lim_chain');
  const [materialId, setMaterialId] = useState(session?.material_id || materials[1]?.id || materials[0]?.id || 'mat_intuition');
  const [humanName, setHumanName] = useState('同学A');
  const [simBatchSteps, setSimBatchSteps] = useState(5);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [pendingStudent, setPendingStudent] = useState<ChatMessage | null>(null);
  const [streamReply, setStreamReply] = useState<{ turn: number; content: string } | null>(null);
  const [showHistory, setShowHistory] = useState(false);
  const [historySessions, setHistorySessions] = useState<TeachingSessionPublic[]>([]);
  const [showAddStudent, setShowAddStudent] = useState(false);
  const scrollRef = useRef<HTMLDivElement | null>(null);

  async function refreshHistory() {
    try {
      setHistorySessions(await api.listSessions());
    } catch {
      /* ignore */
    }
  }

  useEffect(() => {
    refreshHistory();
  }, [session?.session_id, session?.turn]);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [session?.messages.length, pendingStudent, streamReply?.content]);

  async function startNewSession(nextMode = mode, nextArch = archetypeId, nextMat = materialId) {
    setLoading(true);
    setError('');
    try {
      const s = await api.createSession({
        mode: nextMode,
        archetype_id: nextArch,
        human_name: humanName,
        material_id: nextMat,
      });
      onSessionChange(s);
    } catch (e: any) {
      setError(e?.message || '创建课堂会话失败');
    } finally {
      setLoading(false);
    }
  }

  async function runStream(payload: { human_message?: string; steps?: number }, failMsg: string) {
    if (!session) return;
    setLoading(true);
    setError('');
    setPendingStudent(null);
    setStreamReply(null);
    try {
      await api.stepSessionStream(session.session_id, payload, (ev) => {
        if (ev.event === 'student_message') {
          setPendingStudent(ev.message);
          setStreamReply({ turn: ev.turn, content: '' });
        } else if (ev.event === 'teacher_token') {
          setStreamReply((prev) => ({
            turn: ev.turn,
            content: (prev && prev.turn === ev.turn ? prev.content : '') + (ev.delta || ''),
          }));
        } else if (ev.event === 'turn_complete' && ev.session) {
          setPendingStudent(null);
          setStreamReply(null);
          onSessionChange(ev.session);
        }
      });
    } catch (e: any) {
      setError(e?.message || failMsg);
    } finally {
      setPendingStudent(null);
      setStreamReply(null);
      setLoading(false);
    }
  }

  async function runSimSteps(steps: number) {
    await runStream({ steps }, '模拟教学运行失败');
  }

  async function sendHuman(msgText?: string) {
    if (!session) return;
    const content = (msgText ?? input).trim();
    if (!content) return;
    setInput('');
    await runStream({ human_message: content, steps: 1 }, '发送失败');
  }

  async function handleGenerateExercise(exMode: 'auto' | 'verify' | 'probe' = 'auto') {
    if (!session || loading) return;
    setLoading(true);
    setError('');
    try {
      const updated = await api.generateExercise(session.session_id, { mode: exMode });
      onSessionChange(updated);
    } catch (e: any) {
      setError(e?.message || '随堂出题失败');
    } finally {
      setLoading(false);
    }
  }

  async function handleSubmitExercise(exerciseId: string, answer?: string) {
    if (!session || loading) return;
    setLoading(true);
    setError('');
    try {
      const updated = await api.submitExercise(session.session_id, exerciseId, { answer: answer ?? null });
      onSessionChange(updated);
    } catch (e: any) {
      setError(e?.message || '提交随堂作答失败');
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="space-y-4">
      {/* 顶部课堂配置条 */}
      <div className="bg-white border border-slate-200 rounded-2xl p-4 shadow-sm flex flex-wrap items-center gap-3 justify-between">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex bg-slate-100 p-1 rounded-xl">
            <button
              onClick={() => { setMode('simulated'); startNewSession('simulated', archetypeId, materialId); }}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium flex items-center gap-1.5 transition ${
                mode === 'simulated' ? 'bg-white text-indigo-700 shadow-sm' : 'text-slate-600'
              }`}
            >
              <Bot className="w-3.5 h-3.5" /> 模拟学生模式
            </button>
            <button
              onClick={() => { setMode('human'); startNewSession('human', archetypeId, materialId); }}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium flex items-center gap-1.5 transition ${
                mode === 'human' ? 'bg-white text-indigo-700 shadow-sm' : 'text-slate-600'
              }`}
            >
              <User className="w-3.5 h-3.5" /> 真人学生亲自学
            </button>
          </div>

          {mode === 'simulated' ? (
            <div className="flex items-center gap-1.5">
              <select
                value={archetypeId}
                onChange={(e) => { setArchetypeId(e.target.value); startNewSession('simulated', e.target.value, materialId); }}
                className="text-xs border border-slate-200 rounded-xl px-3 py-2 bg-slate-50 text-slate-800 max-w-xs"
              >
                {archetypes.map((a) => (
                  <option key={a.id} value={a.id}>{a.name}</option>
                ))}
              </select>
              <button
                onClick={() => setShowAddStudent(true)}
                className="text-xs px-2.5 py-2 rounded-xl border border-indigo-200 bg-indigo-50 text-indigo-700 hover:bg-indigo-100 flex items-center gap-1 font-medium"
                title="新增自定义模拟学生 Profile"
              >
                <UserPlus className="w-3.5 h-3.5" /> 新增学生
              </button>
            </div>
          ) : (
            <input
              value={humanName}
              onChange={(e) => setHumanName(e.target.value)}
              placeholder="输入你的昵称"
              className="text-xs border border-slate-200 rounded-xl px-3 py-2 bg-slate-50 text-slate-800 w-32"
            />
          )}

          <div className="flex items-center gap-1.5">
            <BookOpen className="w-4 h-4 text-indigo-600" />
            <select
              value={materialId}
              onChange={(e) => { setMaterialId(e.target.value); startNewSession(mode, archetypeId, e.target.value); }}
              className="text-xs border border-slate-200 rounded-xl px-3 py-2 bg-slate-50 text-slate-800"
            >
              {materials.map((m) => (
                <option key={m.id} value={m.id}>{m.name}（{m.style}）</option>
              ))}
            </select>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <button
            onClick={() => { setShowHistory((v) => !v); refreshHistory(); }}
            className={`text-xs px-3 py-2 rounded-xl border flex items-center gap-1 transition ${
              showHistory
                ? 'border-indigo-300 bg-indigo-50 text-indigo-700 font-medium'
                : 'border-slate-200 text-slate-700 hover:bg-slate-50'
            }`}
          >
            <History className="w-3.5 h-3.5" /> 历史对话 ({historySessions.filter((h) => h.messages.length > 0).length})
          </button>
          <button
            onClick={() => startNewSession()}
            disabled={loading}
            className="text-xs px-3 py-2 rounded-xl border border-slate-200 text-slate-700 hover:bg-slate-50 flex items-center gap-1"
          >
            <RefreshCw className="w-3.5 h-3.5" /> 新建课堂
          </button>
          {session && session.turn > 0 && (
            <button
              onClick={onGoToExam}
              className="text-xs px-3.5 py-2 rounded-xl bg-emerald-600 text-white hover:bg-emerald-700 font-medium flex items-center gap-1 shadow-sm"
            >
              进入期末盲测与预测 <ArrowRight className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      </div>

      {error && (
        <div className="bg-rose-50 border border-rose-200 text-rose-700 text-xs rounded-xl px-4 py-2.5">{error}</div>
      )}

      {showHistory && (
        <div className="bg-white border border-indigo-200 rounded-2xl p-4 shadow-sm space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-indigo-800">过往师生对话记录（点击任意记录立即恢复完整对话与认知孪生体）</span>
            <button onClick={() => setShowHistory(false)} className="text-xs text-slate-400 hover:text-slate-600">收起</button>
          </div>
          {historySessions.filter((h) => h.messages.length > 0).length === 0 ? (
            <div className="text-xs text-slate-400 py-2">暂无已产生的师生对话记录，先推进 1 轮教学后会自动保存。</div>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-2 max-h-52 overflow-y-auto">
              {historySessions
                .filter((h) => h.messages.length > 0)
                .map((h) => (
                  <button
                    key={h.session_id}
                    onClick={() => {
                      setMode(h.mode);
                      if (h.archetype_id) setArchetypeId(h.archetype_id);
                      setMaterialId(h.material_id);
                      onSessionChange(h);
                      setShowHistory(false);
                    }}
                    className={`text-left p-2.5 rounded-xl border text-xs transition ${
                      session?.session_id === h.session_id
                        ? 'border-indigo-400 bg-indigo-50/70'
                        : 'border-slate-200 bg-slate-50 hover:border-indigo-300'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2 mb-1">
                      <span className="font-semibold text-slate-800 truncate">{h.student_name}</span>
                      <span className={`text-[10px] px-1.5 py-0.5 rounded-full ${h.mode === 'human' ? 'bg-emerald-100 text-emerald-700' : 'bg-indigo-100 text-indigo-700'}`}>
                        {h.mode === 'human' ? '真人' : '模拟'} · {h.turn}轮
                      </span>
                    </div>
                    <div className="text-[11px] text-slate-500 truncate">{h.material_name}</div>
                    <div className="text-[11px] text-slate-400 truncate mt-0.5">
                      {h.messages[0]?.content?.slice(0, 42)}…
                    </div>
                  </button>
                ))}
            </div>
          )}
        </div>
      )}

      {showAddStudent && (
        <StudentProfileModal
          ontology={ontology}
          onClose={() => setShowAddStudent(false)}
          onCreated={async (arch) => {
            setShowAddStudent(false);
            await onArchetypesRefresh();
            setMode('simulated');
            setArchetypeId(arch.id);
            await startNewSession('simulated', arch.id, materialId);
          }}
        />
      )}

      {/* 主体左右双栏：左自然微积分教学对话，右实时认知孪生体 P̂_t */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
        <div className="lg:col-span-7 xl:col-span-8 bg-white border border-slate-200 rounded-2xl shadow-sm flex flex-col h-[70vh]">
          <div className="px-4 py-3 border-b border-slate-100 flex items-center justify-between">
            <div>
              <h2 className="text-sm font-semibold text-slate-800">微积分自然教学对话区</h2>
              <p className="text-xs text-slate-500">
                当前教案：{session?.material_name} · 教师严格盲态，仅通过对话实时构建右侧认知孪生体
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {session && (
                <button
                  onClick={() => handleGenerateExercise('auto')}
                  disabled={loading}
                  title="由随堂出题智能体生成 1 道不与期末卷重复的微练习卡片（客观硬证据更新）"
                  className="text-xs px-3 py-1.5 rounded-xl bg-amber-500 text-white hover:bg-amber-600 disabled:opacity-50 flex items-center gap-1"
                >
                  <Sparkles className="w-3.5 h-3.5" /> 随堂出 1 题
                </button>
              )}
              {session?.mode === 'simulated' && (
                <>
                  <button
                    onClick={() => runSimSteps(1)}
                    disabled={loading}
                    className="text-xs px-3 py-1.5 rounded-xl bg-indigo-600 text-white hover:bg-indigo-700 disabled:opacity-50 flex items-center gap-1"
                  >
                    <Play className="w-3.5 h-3.5" /> 推进 1 轮
                  </button>
                  <div className="flex items-center gap-1 bg-indigo-50/70 border border-indigo-200 rounded-xl px-2 py-1">
                    <input
                      type="number"
                      min={1}
                      max={30}
                      value={simBatchSteps}
                      disabled={loading}
                      onChange={(e) => setSimBatchSteps(Math.max(1, Math.min(30, Number(e.target.value) || 1)))}
                      className="w-11 text-xs font-mono text-center bg-white border border-indigo-200 rounded-md py-0.5 text-indigo-800"
                      title="设置连续教学轮次（1-30 轮）"
                    />
                    <button
                      onClick={() => runSimSteps(simBatchSteps)}
                      disabled={loading}
                      className="text-xs px-2 py-0.5 rounded-lg text-indigo-700 hover:bg-indigo-100 disabled:opacity-50 flex items-center gap-1 font-medium"
                    >
                      <FastForward className="w-3.5 h-3.5" /> 连续教学 {simBatchSteps} 轮
                    </button>
                  </div>
                </>
              )}
            </div>
          </div>

          <div ref={scrollRef} className="flex-1 overflow-y-auto p-4 space-y-4">
            {!session || (session.messages.length === 0 && !pendingStudent && !streamReply) ? (
              <div className="h-full flex flex-col items-center justify-center text-center text-slate-500 p-6">
                <p className="text-sm font-medium text-slate-700 mb-1">
                  {session?.mode === 'simulated'
                    ? '点击右上角「推进 1 轮」或「自动连续教学 3 轮」开始双轨协同演化对话'
                    : '直接向微积分老师提问或尝试解题，右侧会实时展示老师眼中你的掌握度变化'}
                </p>
                {session?.mode === 'human' && (
                  <div className="mt-4 flex flex-wrap gap-2 justify-center max-w-xl">
                    {HUMAN_STARTERS.map((q, idx) => (
                      <button
                        key={idx}
                        onClick={() => sendHuman(q)}
                        disabled={loading}
                        className="text-xs text-left bg-slate-50 hover:bg-indigo-50 border border-slate-200 hover:border-indigo-300 rounded-xl px-3 py-2 text-slate-700 transition"
                      >
                        <MarkdownView content={q} inline />
                      </button>
                    ))}
                  </div>
                )}
              </div>
            ) : (
              session.messages.map((m, idx) => (
                <div key={idx} className={`flex ${m.role === 'student' ? 'justify-end' : 'justify-start'}`}>
                  <div
                    className={`max-w-[85%] rounded-2xl px-4 py-3 text-sm ${
                      m.role === 'student'
                        ? 'bg-indigo-600 text-white rounded-br-sm'
                        : 'bg-slate-50 border border-slate-200 text-slate-800 rounded-bl-sm'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-3 mb-1 text-[11px] opacity-80">
                      <span>{m.role === 'student' ? `第 ${m.turn} 轮 · 学生` : `第 ${m.turn} 轮 · 微积分教师`}</span>
                      {m.material_refs.length > 0 && (
                        <span className="px-1.5 py-0.2 rounded bg-indigo-100 text-indigo-800">
                          教案：{m.material_refs[0]}
                        </span>
                      )}
                    </div>
                    {m.role === 'student' ? (
                      <MarkdownView content={m.content} inverted />
                    ) : (
                      <>
                        <MarkdownView content={m.content} />
                        {m.exercise && (() => {
                          const ex = m.exercise;
                          const answered = Boolean(ex.student_answer);
                          const purposeBadge =
                            ex.purpose === 'remediate_misconception'
                              ? '误解纠偏验证'
                              : ex.purpose === 'probe_adjacent'
                              ? '相邻盲区摸底'
                              : '闭环随堂验证';
                          return (
                            <div className="mt-2.5 rounded-xl border border-amber-200 bg-white p-3 space-y-2.5 shadow-sm">
                              <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                                <span className="px-2 py-0.5 rounded-full bg-amber-100 text-amber-800 font-semibold">
                                  随堂微练习 · {purposeBadge}
                                </span>
                                <span className="text-slate-400 font-mono">
                                  IRT 难度 {ex.difficulty >= 0 ? `+${ex.difficulty}` : ex.difficulty}
                                </span>
                              </div>
                              <div className="text-sm text-slate-800">
                                <MarkdownView content={ex.stem} />
                              </div>
                              <div className="grid grid-cols-1 gap-1.5">
                                {(['A', 'B', 'C', 'D'] as const).map((opt) => {
                                  const optText = ex.options[opt];
                                  if (!optText) return null;
                                  const isPicked = ex.student_answer === opt;
                                  const isCorrectOpt = answered && ex.correct_answer === opt;
                                  let cls = 'border-slate-200 bg-slate-50/70 hover:border-indigo-400 hover:bg-indigo-50/50 text-slate-700';
                                  if (answered) {
                                    if (isCorrectOpt) {
                                      cls = 'border-emerald-400 bg-emerald-50 text-emerald-900 font-medium';
                                    } else if (isPicked && !ex.is_correct) {
                                      cls = 'border-rose-400 bg-rose-50 text-rose-900';
                                    } else {
                                      cls = 'border-slate-200 bg-slate-50/40 text-slate-500';
                                    }
                                  }
                                  return (
                                    <button
                                      key={opt}
                                      type="button"
                                      disabled={answered || loading}
                                      onClick={() => handleSubmitExercise(ex.exercise_id, opt)}
                                      className={`w-full text-left px-3 py-2 rounded-lg border text-xs flex items-start gap-2 transition ${cls}`}
                                    >
                                      <span className="font-mono font-bold shrink-0 mt-0.5">{opt}.</span>
                                      <span className="flex-1"><MarkdownView content={optText} /></span>
                                      {answered && isCorrectOpt && <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" />}
                                      {answered && isPicked && !ex.is_correct && <XCircle className="w-4 h-4 text-rose-600 shrink-0" />}
                                    </button>
                                  );
                                })}
                              </div>
                              {!answered && session?.mode === 'simulated' && (
                                <button
                                  type="button"
                                  disabled={loading}
                                  onClick={() => handleSubmitExercise(ex.exercise_id)}
                                  className="w-full py-1.5 rounded-lg bg-indigo-600 text-white text-xs font-medium hover:bg-indigo-700 disabled:opacity-50"
                                >
                                  让模拟学生作答并更新认知孪生体
                                </button>
                              )}
                              {answered && ex.explanation && (
                                <div className="text-xs rounded-lg bg-slate-50 border border-slate-200 px-2.5 py-2 text-slate-700">
                                  <span className="font-semibold text-indigo-700">解析：</span>
                                  <MarkdownView content={ex.explanation} />
                                </div>
                              )}
                            </div>
                          );
                        })()}
                        {m.pedagogical_actions && m.pedagogical_actions.length > 0 && (
                          <div className="mt-2.5 pt-2 border-t border-slate-200/70 flex flex-wrap items-center gap-1.5">
                            <span className="text-[10px] text-slate-400">基于认知状态决策：</span>
                            {m.pedagogical_actions.map((act, i) => (
                              <span
                                key={i}
                                className="text-[10px] px-2 py-0.5 rounded-full bg-emerald-50 text-emerald-700 border border-emerald-200"
                              >
                                {act}
                              </span>
                            ))}
                          </div>
                        )}
                        {m.material_refs && m.material_refs.length > 0 && (
                          <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
                            <span className="text-[10px] text-slate-400">真实教案出处：</span>
                            {m.material_refs.map((ref, i) => (
                              <span
                                key={i}
                                className="text-[10px] px-2 py-0.5 rounded-full bg-indigo-50 text-indigo-700 border border-indigo-200"
                              >
                                {ref}
                              </span>
                            ))}
                          </div>
                        )}
                      </>
                    )}
                  </div>
                </div>
              ))
            )}
            {pendingStudent && (
              <div className="flex justify-end">
                <div className="max-w-[85%] rounded-2xl px-4 py-3 text-sm bg-indigo-600 text-white rounded-br-sm">
                  <div className="mb-1 text-[11px] opacity-80">第 {pendingStudent.turn} 轮 · 学生</div>
                  <MarkdownView content={pendingStudent.content} inverted />
                </div>
              </div>
            )}
            {streamReply && (
              <div className="flex justify-start">
                <div className="max-w-[85%] rounded-2xl px-4 py-3 text-sm bg-slate-50 border border-indigo-200 text-slate-800 rounded-bl-sm">
                  <div className="flex items-center gap-2 mb-1 text-[11px] text-indigo-600">
                    <span>第 {streamReply.turn} 轮 · 微积分教师</span>
                    <span className="animate-pulse">正在讲授…</span>
                  </div>
                  {streamReply.content ? (
                    <MarkdownView content={streamReply.content} />
                  ) : (
                    <div className="text-xs text-slate-400 animate-pulse">正在组织讲解思路…</div>
                  )}
                </div>
              </div>
            )}
            {loading && !streamReply && (
              <div className="text-xs text-indigo-600 animate-pulse px-2">正在进行自然教学对话并静默更新认知孪生体…</div>
            )}
          </div>

          {session?.mode === 'human' && (
            <div className="p-3 border-t border-slate-100 flex gap-2">
              <input
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => e.key === 'Enter' && !e.shiftKey && sendHuman()}
                placeholder="输入你的微积分问题、推导过程或回答老师的追问..."
                className="flex-1 text-sm border border-slate-200 rounded-xl px-3.5 py-2 focus:outline-none focus:border-indigo-400"
              />
              <button
                onClick={() => sendHuman()}
                disabled={loading || !input.trim()}
                className="px-4 py-2 rounded-xl bg-indigo-600 text-white text-sm font-medium hover:bg-indigo-700 disabled:opacity-50 flex items-center gap-1"
              >
                <Send className="w-4 h-4" /> 发送
              </button>
            </div>
          )}
        </div>

        <div className="lg:col-span-5 xl:col-span-4 h-[70vh]">
          {session && (
            <CognitiveTwinPanel
              twin={session.twin}
              ontology={ontology}
              studentName={session.student_name}
              mode={session.mode}
              livePredictedScore={session.live_predicted_score}
              liveMaxScore={session.live_max_score}
              liveScoreDelta={session.live_score_delta}
              liveScoreCiLow={session.live_score_ci_low}
              liveScoreCiHigh={session.live_score_ci_high}
              liveUnobservedRatio={session.live_unobserved_ratio}
              recommendedProbes={session.recommended_probes}
            />
          )}
        </div>
      </div>
    </div>
  );
}
