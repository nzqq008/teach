import { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowUp,
  BookOpen,
  Check,
  CheckCircle2,
  GraduationCap,
  History,
  PanelRightClose,
  PanelRightOpen,
  Pencil,
  Plus,
  ShieldCheck,
  Sparkles,
  Trash2,
  X,
  XCircle,
} from 'lucide-react';
import { api } from '../api';
import type {
  CalculusOntology,
  ChatMessage,
  TeachingMaterial,
  TeachingSessionPublic,
} from '../types';
import { CognitiveTwinPanel } from './CognitiveTwinPanel';
import { MarkdownView } from './MarkdownView';

interface Props {
  ontology: CalculusOntology;
  materials: TeachingMaterial[];
  session: TeachingSessionPublic | null;
  onSessionChange: (s: TeachingSessionPublic) => void;
}

const STARTER_PROMPTS = [
  {
    tag: '等价无穷小',
    text: '老师，计算 $\\lim_{x \\to 0} \\frac{\\tan x - \\sin x}{x^3}$ 时我直接把 $\\tan x$ 和 $\\sin x$ 都换成 $x$ 算出 $0$，错在哪了？',
  },
  {
    tag: '极值与拐点',
    text: '为什么 $f\'(x_0)=0$ 不一定是极值点，$f\'\'(x_0)=0$ 也不一定是拐点？',
  },
  {
    tag: '变上限积分',
    text: '变上限积分 $\\int_0^{x^2} \\sin t \\,\\mathrm{d}t$ 求导为什么还要乘以 $2x$？',
  },
];

export function CalculusClassroom({
  ontology,
  materials,
  session,
  onSessionChange,
}: Props) {
  const [materialId, setMaterialId] = useState(
    session?.material_id || materials[0]?.id || 'mat_tongji_structured'
  );
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [pendingStudent, setPendingStudent] = useState<ChatMessage | null>(null);
  const [streamReply, setStreamReply] = useState<{
    turn: number;
    content: string;
    phase?: 'analyzing' | 'streaming' | 'preparing_probe';
  } | null>(null);
  const [showHistory, setShowHistory] = useState(false);
  const [showSidebar, setShowSidebar] = useState<boolean>(() =>
    typeof window !== 'undefined' ? window.innerWidth >= 1180 : true
  );
  const [historySessions, setHistorySessions] = useState<TeachingSessionPublic[]>([]);
  const [editingSessionId, setEditingSessionId] = useState<string | null>(null);
  const [editingTitle, setEditingTitle] = useState('');
  const [symbolicDrafts, setSymbolicDrafts] = useState<Record<string, string>>({});
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const miscNameMap = Object.fromEntries(ontology.misconceptions.map((m) => [m.id, m.name]));

  async function refreshHistory() {
    try {
      const all = await api.listSessions();
      setHistorySessions(all.filter((s) => s.mode === 'human' && s.messages.length > 0));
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
  }, [session?.messages.length, pendingStudent, streamReply?.content, streamReply?.phase]);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(el.scrollHeight, 144)}px`;
  }, [input]);

  async function handleRenameSession(sessionId: string) {
    const next = editingTitle.trim();
    if (!next) {
      setEditingSessionId(null);
      return;
    }
    try {
      const updated = await api.renameSession(sessionId, next);
      if (session?.session_id === sessionId) {
        onSessionChange(updated);
      }
      await refreshHistory();
    } catch (e: any) {
      setError(e?.message || '重命名失败');
    } finally {
      setEditingSessionId(null);
    }
  }

  async function handleDeleteSession(sessionId: string) {
    try {
      await api.deleteSession(sessionId);
      const remaining = historySessions.filter((s) => s.session_id !== sessionId);
      setHistorySessions(remaining);
      if (session?.session_id === sessionId) {
        if (remaining.length > 0) {
          setMaterialId(remaining[0].material_id);
          onSessionChange(remaining[0]);
        } else {
          await startNewSession();
        }
      }
    } catch (e: any) {
      setError(e?.message || '删除会话失败');
    }
  }

  async function startNewSession(nextMat = materialId) {
    setLoading(true);
    setError('');
    try {
      const s = await api.createSession({
        human_name: '学习者',
        material_id: nextMat,
      });
      onSessionChange(s);
    } catch (e: any) {
      setError(e?.message || '创建新对话失败');
    } finally {
      setLoading(false);
    }
  }

  async function sendMessage(msgText?: string) {
    if (!session || loading) return;
    const content = (msgText ?? input).trim();
    if (!content) return;
    setInput('');
    setLoading(true);
    setError('');
    setPendingStudent(null);
    setStreamReply(null);
    try {
      await api.stepSessionStream(
        session.session_id,
        { human_message: content },
        (ev) => {
          if (ev.event === 'student_message') {
            setPendingStudent(ev.message);
            setStreamReply({ turn: ev.turn, content: '', phase: 'analyzing' });
          } else if (ev.event === 'teacher_token') {
            setStreamReply((prev) => ({
              turn: ev.turn,
              content: (prev && prev.turn === ev.turn ? prev.content : '') + (ev.delta || ''),
              phase: 'streaming',
            }));
          } else if (ev.event === 'status' && ev.phase === 'preparing_probe') {
            setStreamReply((prev) =>
              prev ? { ...prev, phase: 'preparing_probe' } : { turn: ev.turn, content: '', phase: 'preparing_probe' }
            );
          } else if (ev.event === 'turn_complete' && ev.session) {
            setPendingStudent(null);
            setStreamReply(null);
            onSessionChange(ev.session);
          }
        }
      );
    } catch (e: any) {
      setError(e?.message || '发送失败，请稍后重试');
    } finally {
      setPendingStudent(null);
      setStreamReply(null);
      setLoading(false);
    }
  }

  async function handleGenerateExercise(questionType: 'auto' | 'choice' | 'symbolic' = 'auto') {
    if (!session || loading) return;
    setLoading(true);
    setError('');
    try {
      const updated = await api.generateExercise(session.session_id, {
        mode: 'auto',
        question_type: questionType,
      });
      onSessionChange(updated);
    } catch (e: any) {
      setError(e?.message || '生成随堂探针失败');
    } finally {
      setLoading(false);
    }
  }

  async function handleSubmitExercise(exerciseId: string, answer: string) {
    if (!session || loading) return;
    const trimmed = answer.trim();
    if (!trimmed) return;
    setLoading(true);
    setError('');
    setStreamReply(null);
    try {
      await api.submitExerciseStream(
        session.session_id,
        exerciseId,
        { answer: trimmed },
        (ev) => {
          if (ev.event === 'probe_graded' && ev.session) {
            onSessionChange(ev.session);
            setStreamReply({ turn: ev.turn, content: '' });
          } else if (ev.event === 'teacher_token') {
            setStreamReply((prev) => ({
              turn: ev.turn,
              content: (prev && prev.turn === ev.turn ? prev.content : '') + (ev.delta || ''),
            }));
          } else if (ev.event === 'turn_complete' && ev.session) {
            setStreamReply(null);
            onSessionChange(ev.session);
          }
        }
      );
    } catch (e: any) {
      setError(e?.message || '提交作答失败');
    } finally {
      setStreamReply(null);
      setLoading(false);
    }
  }

  return (
    <div className="max-w-[1640px] w-full mx-auto flex-1 flex h-[calc(100vh-3.25rem)] overflow-hidden">
      {/* 主对话学习区 */}
      <section className="flex-1 flex flex-col min-w-0 bg-[#fafafa]">
        {/* 顶部极简工具栏 */}
        <div className="h-11 px-5 bg-white/75 backdrop-blur border-b border-zinc-200/70 flex items-center justify-between gap-3 shrink-0">
          <div className="flex items-center gap-2 min-w-0">
            <BookOpen className="w-3.5 h-3.5 text-zinc-400 shrink-0" />
            <select
              value={materialId}
              onChange={(e) => {
                setMaterialId(e.target.value);
                startNewSession(e.target.value);
              }}
              className="text-xs bg-transparent text-zinc-700 font-medium focus:outline-none cursor-pointer truncate max-w-[260px]"
              title="切换参考教材与讲解风格"
            >
              {materials.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name}（{m.style}）
                </option>
              ))}
            </select>
          </div>

          <div className="flex items-center gap-1.5 shrink-0">
            {(session?.compacted_up_to ?? 0) > 0 && (
              <span
                className="hidden md:inline-flex items-center text-[11px] px-2 py-1 rounded-lg bg-zinc-100/80 text-zinc-500 border border-zinc-200/60"
                title={`已自动压缩前 ${session?.compacted_up_to} 条早期对话为课堂板书，当前活跃上下文约 ${session?.active_context_tokens ?? 0} tokens`}
              >
                已整理早期板书
              </span>
            )}
            <button
              onClick={() => {
                setShowHistory((v) => !v);
                refreshHistory();
              }}
              className={`text-xs px-2.5 py-1.5 rounded-lg border flex items-center gap-1.5 transition ${
                showHistory
                  ? 'border-zinc-300 bg-zinc-100 text-zinc-900 font-medium'
                  : 'border-zinc-200 bg-white text-zinc-600 hover:bg-zinc-50'
              }`}
            >
              <History className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">历史</span>
              {historySessions.length > 0 && (
                <span className="text-[10px] text-zinc-400">{historySessions.length}</span>
              )}
            </button>

            <button
              onClick={() => startNewSession()}
              disabled={loading}
              className="text-xs px-2.5 py-1.5 rounded-lg border border-zinc-200 bg-white text-zinc-600 hover:bg-zinc-50 flex items-center gap-1 transition"
            >
              <Plus className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">新对话</span>
            </button>

            <button
              onClick={() => setShowSidebar((v) => !v)}
              className={`text-xs px-2.5 py-1.5 rounded-lg border flex items-center gap-1.5 transition ${
                showSidebar
                  ? 'border-zinc-300 bg-zinc-100 text-zinc-900 font-medium'
                  : 'border-zinc-200 bg-white text-zinc-600 hover:bg-zinc-50'
              }`}
              title={showSidebar ? '收起学习档案' : '查看学习档案与错因本'}
            >
              {showSidebar ? (
                <PanelRightClose className="w-3.5 h-3.5" />
              ) : (
                <PanelRightOpen className="w-3.5 h-3.5" />
              )}
              <span>学习档案</span>
              {(session?.twin.pending_verify_kcs?.length ?? 0) > 0 && (
                <span className="text-[10px] px-1.5 py-0.2 rounded-full bg-amber-100 text-amber-800 font-medium">
                  {session?.twin.pending_verify_kcs?.length}
                </span>
              )}
            </button>
          </div>
        </div>

        {/* 历史对话抽屉 */}
        {showHistory && (
          <div className="px-5 py-3 bg-white border-b border-slate-200/80 space-y-2 shrink-0">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-slate-700">最近学习记录</span>
              <button
                onClick={() => setShowHistory(false)}
                className="text-slate-400 hover:text-slate-600"
              >
                收起
              </button>
            </div>
            {historySessions.length === 0 ? (
              <div className="text-xs text-slate-400 py-1">暂无历史对话，开始提问后会自动保存。</div>
            ) : (
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2 max-h-44 overflow-y-auto">
                {historySessions.map((h) => {
                  const isEditing = editingSessionId === h.session_id;
                  const displayTitle = h.title || `${h.messages[0]?.content?.slice(0, 26) || '微积分对话'}…`;
                  return (
                    <div
                      key={h.session_id}
                      className={`group rounded-lg border text-xs transition px-3 py-2 flex flex-col gap-1 ${
                        session?.session_id === h.session_id
                          ? 'border-slate-400 bg-slate-50'
                          : 'border-slate-200/80 bg-white hover:border-slate-300'
                      }`}
                    >
                      {isEditing ? (
                        <div className="flex items-center gap-1">
                          <input
                            type="text"
                            value={editingTitle}
                            autoFocus
                            onChange={(e) => setEditingTitle(e.target.value)}
                            onKeyDown={(e) => {
                              if (e.nativeEvent.isComposing) return;
                              if (e.key === 'Enter') handleRenameSession(h.session_id);
                              if (e.key === 'Escape') setEditingSessionId(null);
                            }}
                            className="flex-1 min-w-0 text-xs px-1.5 py-0.5 rounded border border-slate-300 bg-white focus:outline-none focus:border-slate-500"
                          />
                          <button
                            type="button"
                            onClick={() => handleRenameSession(h.session_id)}
                            className="p-0.5 text-emerald-600 hover:text-emerald-700"
                            title="保存"
                          >
                            <Check className="w-3.5 h-3.5" />
                          </button>
                          <button
                            type="button"
                            onClick={() => setEditingSessionId(null)}
                            className="p-0.5 text-slate-400 hover:text-slate-600"
                            title="取消"
                          >
                            <X className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      ) : (
                        <div className="flex items-center justify-between gap-1.5">
                          <button
                            type="button"
                            onClick={() => {
                              setMaterialId(h.material_id);
                              onSessionChange(h);
                              setShowHistory(false);
                            }}
                            className="flex-1 min-w-0 text-left text-slate-800 font-medium truncate"
                            title={displayTitle}
                          >
                            {displayTitle}
                          </button>
                          <div className="flex items-center gap-1 shrink-0 opacity-70 group-hover:opacity-100">
                            <button
                              type="button"
                              onClick={() => {
                                setEditingSessionId(h.session_id);
                                setEditingTitle(displayTitle);
                              }}
                              className="p-0.5 text-slate-400 hover:text-slate-700"
                              title="重命名"
                            >
                              <Pencil className="w-3 h-3" />
                            </button>
                            <button
                              type="button"
                              onClick={() => handleDeleteSession(h.session_id)}
                              className="p-0.5 text-slate-400 hover:text-rose-600"
                              title="删除对话"
                            >
                              <Trash2 className="w-3 h-3" />
                            </button>
                          </div>
                        </div>
                      )}
                      <div className="flex items-center justify-between text-[11px] text-slate-400">
                        <span className="truncate">{h.material_name}</span>
                        <span className="shrink-0 ml-2">{h.turn} 轮</span>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        )}

        {error && (
          <div className="mx-5 mt-3 bg-rose-50 border border-rose-200 text-rose-700 text-xs rounded-xl px-3.5 py-2">
            {error}
          </div>
        )}

        {/* 对话内容流 */}
        <div ref={scrollRef} className="flex-1 overflow-y-auto px-5 py-7">
          <div className="max-w-3xl mx-auto space-y-6">
            {!session || (session.messages.length === 0 && !pendingStudent && !streamReply) ? (
              <div className="pt-14 pb-6 flex flex-col items-center text-center animate-fade-up">
                <div className="w-11 h-11 rounded-2xl bg-zinc-900 text-white flex items-center justify-center shadow-sm mb-4">
                  <GraduationCap className="w-5 h-5" />
                </div>
                <h2 className="text-2xl font-semibold tracking-tight text-zinc-900">
                  今天想攻克哪道微积分问题？
                </h2>
                <p className="text-[13px] text-zinc-500 mt-2.5 max-w-md leading-relaxed">
                  直接发题目、贴出你的推导过程，或告诉老师卡在哪一步。系统会像真人名师一样诊断思维误区，并在合适时机出微变式题帮你确认真正掌握。
                </p>

                <div className="mt-8 grid grid-cols-1 gap-2.5 w-full max-w-xl">
                  {STARTER_PROMPTS.map((item, idx) => (
                    <button
                      key={idx}
                      onClick={() => sendMessage(item.text)}
                      disabled={loading}
                      className="group text-left bg-white hover:bg-zinc-50/90 border border-zinc-200/85 hover:border-zinc-300 rounded-2xl px-4 py-3.5 transition-all shadow-2xs hover:shadow-xs"
                    >
                      <div className="flex items-center justify-between mb-1">
                        <span className="text-[11px] font-medium text-zinc-400 group-hover:text-zinc-600 transition">
                          {item.tag}
                        </span>
                        <ArrowUp className="w-3.5 h-3.5 text-zinc-300 group-hover:text-zinc-600 rotate-45 transition" />
                      </div>
                      <div className="text-[13px] text-zinc-700 leading-relaxed">
                        <MarkdownView content={item.text} inline />
                      </div>
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              session.messages.map((m, idx) => (
                <div
                  key={idx}
                  className={`flex animate-fade-up ${m.role === 'student' ? 'justify-end' : 'justify-start gap-3'}`}
                >
                  {m.role === 'teacher' && (
                    <div className="w-7 h-7 rounded-full bg-zinc-900 text-white flex items-center justify-center shrink-0 mt-0.5 shadow-2xs">
                      <GraduationCap className="w-3.5 h-3.5" />
                    </div>
                  )}
                  <div
                    className={
                      m.role === 'student'
                        ? 'max-w-[80%] rounded-2xl rounded-br-md px-4 py-2.5 text-sm bg-zinc-100/95 border border-zinc-200/75 text-zinc-900'
                        : 'flex-1 min-w-0 max-w-[92%] text-sm text-zinc-800'
                    }
                  >
                    {m.role === 'student' ? (
                      <MarkdownView content={m.content} />
                    ) : (
                      <div className="bg-white border border-zinc-200/75 rounded-2xl px-5 py-4 shadow-2xs">
                        <MarkdownView content={m.content} />
                        {m.material_refs.length > 0 && (
                          <div className="mt-3 pt-2.5 border-t border-zinc-100 flex items-center gap-1.5 flex-wrap">
                            {m.material_refs.slice(0, 2).map((ref, rIdx) => (
                              <span
                                key={rIdx}
                                className="inline-flex items-center gap-1 text-[11px] px-2 py-0.5 rounded-md bg-zinc-50 border border-zinc-200/70 text-zinc-500 max-w-[280px] truncate"
                              >
                                <BookOpen className="w-3 h-3 shrink-0 text-zinc-400" />
                                <span className="truncate">{ref}</span>
                              </span>
                            ))}
                          </div>
                        )}

                        {m.exercise && (() => {
                          const ex = m.exercise;
                          const answered = Boolean(ex.student_answer);
                          const isSymbolic = ex.question_type === 'symbolic';
                          const draft = symbolicDrafts[ex.exercise_id] ?? '';
                          const purposeLabel =
                            ex.purpose === 'remediate_misconception'
                              ? '误解纠偏探针'
                              : ex.purpose === 'probe_adjacent'
                              ? '关联盲区摸底'
                              : '无提示独立排雷';
                          return (
                            <div
                              className={`mt-4 rounded-xl border border-zinc-200/85 border-l-2 bg-zinc-50/65 p-4 space-y-3 ${
                                answered
                                  ? ex.is_correct
                                    ? 'border-l-emerald-500'
                                    : 'border-l-rose-500'
                                  : 'border-l-amber-500'
                              }`}
                            >
                              <div className="flex items-center justify-between gap-2 text-[11px]">
                                <span className="font-medium text-slate-700">
                                  随堂练习 · {purposeLabel}
                                </span>
                                {answered && (
                                  <span
                                    className={`font-medium ${
                                      ex.is_correct ? 'text-emerald-600' : 'text-rose-600'
                                    }`}
                                  >
                                    {ex.is_correct ? '回答正确' : '回答有误'}
                                  </span>
                                )}
                              </div>

                              <div className="text-sm text-slate-800">
                                <MarkdownView content={ex.stem} />
                              </div>

                              {isSymbolic ? (
                                <div className="space-y-2">
                                  {!answered ? (
                                    <>
                                      <div className="flex items-center gap-2">
                                        <input
                                          type="text"
                                          value={draft}
                                          disabled={loading}
                                          onChange={(e) =>
                                            setSymbolicDrafts((prev) => ({
                                              ...prev,
                                              [ex.exercise_id]: e.target.value,
                                            }))
                                          }
                                          onKeyDown={(e) => {
                                            if (e.nativeEvent.isComposing) return;
                                            if (e.key === 'Enter' && draft.trim()) {
                                              e.preventDefault();
                                              handleSubmitExercise(ex.exercise_id, draft);
                                            }
                                          }}
                                          placeholder={
                                            ex.answer_placeholder || '输入数值或数学表达式，如 -1/6 或 6*x*cos(3*x^2)'
                                          }
                                          className="flex-1 text-xs font-mono px-3 py-2 rounded-lg border border-slate-300 bg-white text-slate-800 focus:outline-none focus:border-slate-500"
                                        />
                                        <button
                                          type="button"
                                          disabled={loading || !draft.trim()}
                                          onClick={() => handleSubmitExercise(ex.exercise_id, draft)}
                                          className="text-xs px-3.5 py-2 rounded-lg bg-slate-900 text-white hover:bg-slate-800 disabled:bg-slate-200 disabled:text-slate-400 transition shrink-0"
                                        >
                                          提交验证
                                        </button>
                                      </div>
                                      <div className="flex items-center gap-1 flex-wrap">
                                        <span className="text-[10px] text-slate-400 mr-0.5">快捷符号：</span>
                                        {['^', 'sqrt()', 'sin()', 'cos()', 'exp()', 'ln()', 'pi'].map((sym) => (
                                          <button
                                            key={sym}
                                            type="button"
                                            disabled={loading}
                                            onClick={() =>
                                              setSymbolicDrafts((prev) => ({
                                                ...prev,
                                                [ex.exercise_id]: (prev[ex.exercise_id] ?? '') + sym,
                                              }))
                                            }
                                            className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-white border border-slate-200 text-slate-600 hover:border-slate-400 hover:text-slate-900 transition"
                                          >
                                            {sym}
                                          </button>
                                        ))}
                                      </div>
                                      {draft.trim() && (
                                        <div className="text-[11px] text-slate-500 bg-white/80 border border-slate-200/70 rounded-lg px-3 py-1.5 flex items-center gap-2">
                                          <span className="text-slate-400 shrink-0">公式预览：</span>
                                          <MarkdownView content={`$${draft.trim()}$`} inline />
                                        </div>
                                      )}
                                    </>
                                  ) : (
                                    <div
                                      className={`rounded-lg border px-3 py-2 text-xs flex items-center justify-between gap-2 ${
                                        ex.is_correct
                                          ? 'border-emerald-300 bg-emerald-50/70 text-emerald-900'
                                          : 'border-rose-300 bg-rose-50/70 text-rose-900'
                                      }`}
                                    >
                                      <div className="space-y-0.5">
                                        <div>
                                          你的答案：<code className="font-mono font-semibold">{ex.student_answer}</code>
                                        </div>
                                        {!ex.is_correct && ex.correct_answer && (
                                          <div>
                                            标准答案：<code className="font-mono font-semibold">{ex.correct_answer}</code>
                                          </div>
                                        )}
                                      </div>
                                      {ex.is_correct ? (
                                        <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" />
                                      ) : (
                                        <XCircle className="w-4 h-4 text-rose-500 shrink-0" />
                                      )}
                                    </div>
                                  )}
                                </div>
                              ) : (
                                <div className="grid grid-cols-1 gap-1.5">
                                  {(['A', 'B', 'C', 'D'] as const).map((opt) => {
                                    const optText = ex.options[opt];
                                    if (!optText) return null;
                                    const isPicked = ex.student_answer === opt;
                                    const isCorrectOpt = answered && ex.correct_answer === opt;
                                    let cls =
                                      'border-slate-200 bg-white hover:border-slate-400 text-slate-700';
                                    if (answered) {
                                      if (isCorrectOpt) {
                                        cls = 'border-emerald-400 bg-emerald-50/80 text-emerald-900 font-medium';
                                      } else if (isPicked && !ex.is_correct) {
                                        cls = 'border-rose-300 bg-rose-50/80 text-rose-900';
                                      } else {
                                        cls = 'border-slate-200/70 bg-white/60 text-slate-400';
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
                                        <span className="font-mono font-semibold shrink-0 mt-0.5">{opt}.</span>
                                        <span className="flex-1">
                                          <MarkdownView content={optText} />
                                        </span>
                                        {answered && isCorrectOpt && (
                                          <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" />
                                        )}
                                        {answered && isPicked && !ex.is_correct && (
                                          <XCircle className="w-4 h-4 text-rose-500 shrink-0" />
                                        )}
                                      </button>
                                    );
                                  })}
                                </div>
                              )}

                              {answered && (ex.triggered_misconception_ids?.length ?? 0) > 0 && (
                                <div className="flex flex-wrap gap-1.5">
                                  {ex.triggered_misconception_ids!.map((mid) => (
                                    <span
                                      key={mid}
                                      className="inline-flex items-center gap-1 text-[11px] px-2 py-0.5 rounded-md bg-rose-50 border border-rose-200 text-rose-700 font-medium"
                                    >
                                      <AlertTriangle className="w-3 h-3" />
                                      命中误解：{miscNameMap[mid] ?? mid}
                                    </span>
                                  ))}
                                </div>
                              )}

                              {answered && ex.is_correct && (ex.cleared_misconception_ids?.length ?? 0) > 0 && (
                                <div className="flex flex-wrap gap-1.5">
                                  {ex.cleared_misconception_ids!.map((mid) => (
                                    <span
                                      key={mid}
                                      className="inline-flex items-center gap-1 text-[11px] px-2 py-0.5 rounded-md bg-emerald-50 border border-emerald-200 text-emerald-700 font-medium"
                                    >
                                      <ShieldCheck className="w-3 h-3" />
                                      排雷通过：{miscNameMap[mid] ?? mid}
                                    </span>
                                  ))}
                                </div>
                              )}

                              {answered && ex.explanation && (
                                <div className="text-xs rounded-lg bg-white border border-zinc-200/80 px-3 py-2.5 text-zinc-600">
                                  <span className="font-semibold text-zinc-800">解析：</span>
                                  <MarkdownView content={ex.explanation} />
                                </div>
                              )}
                            </div>
                          );
                        })()}
                      </div>
                    )}
                  </div>
                </div>
              ))
            )}

            {pendingStudent && (
              <div className="flex justify-end animate-fade-up">
                <div className="max-w-[80%] rounded-2xl rounded-br-md px-4 py-2.5 text-sm bg-zinc-100/95 border border-zinc-200/75 text-zinc-900">
                  <MarkdownView content={pendingStudent.content} />
                </div>
              </div>
            )}

            {streamReply && (
              <div className="flex justify-start gap-3 animate-fade-up">
                <div className="w-7 h-7 rounded-full bg-zinc-900 text-white flex items-center justify-center shrink-0 mt-0.5 shadow-2xs">
                  <GraduationCap className="w-3.5 h-3.5" />
                </div>
                <div className="flex-1 min-w-0 max-w-[92%] rounded-2xl px-5 py-4 text-sm bg-white border border-zinc-200/80 text-zinc-800 shadow-2xs">
                  <div className="flex items-center gap-2 mb-2 text-[11px] text-zinc-400">
                    <span className="w-1.5 h-1.5 rounded-full bg-zinc-400 animate-pulse" />
                    <span>
                      {streamReply.phase === 'preparing_probe'
                        ? '正在为你准备一道无提示小变式题…'
                        : streamReply.content
                        ? '正在讲解…'
                        : '正在结合学习档案诊断思路…'}
                    </span>
                  </div>
                  {streamReply.content ? (
                    <MarkdownView content={streamReply.content} />
                  ) : (
                    <div className="h-4 w-40 rounded bg-zinc-100 animate-pulse" />
                  )}
                  {streamReply.phase === 'preparing_probe' && (
                    <div className="mt-3 rounded-xl border border-dashed border-amber-300/80 bg-amber-50/40 px-3.5 py-2.5 text-xs text-amber-800 flex items-center gap-2 animate-pulse">
                      <Sparkles className="w-3.5 h-3.5 text-amber-500 shrink-0" />
                      <span>正在根据当前易错点生成随堂独立验真题…</span>
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>
        </div>

        {/* 底部悬浮输入栏（Claude / ChatGPT 风格） */}
        <div className="px-5 pb-4 pt-2 bg-gradient-to-t from-[#fafafa] via-[#fafafa] to-transparent shrink-0">
          <div className="max-w-3xl mx-auto">
            <div className="bg-white border border-zinc-200/90 focus-within:border-zinc-400 focus-within:shadow-md rounded-2xl shadow-sm px-4 pt-3 pb-2.5 transition-all">
              <textarea
                ref={textareaRef}
                rows={1}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.nativeEvent.isComposing) return;
                  if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    sendMessage();
                  }
                }}
                placeholder="输入微积分问题、你的解题步骤，或回答老师的提问…"
                className="w-full text-[14px] text-zinc-900 placeholder:text-zinc-400 resize-none max-h-36 focus:outline-none leading-relaxed bg-transparent"
              />
              <div className="mt-2 pt-2 border-t border-zinc-100 flex items-center justify-between gap-2">
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => handleGenerateExercise('symbolic')}
                    disabled={loading || !session}
                    className="text-[11px] px-2.5 py-1 rounded-lg border border-zinc-200/80 bg-zinc-50/70 text-zinc-600 hover:bg-zinc-100 hover:text-zinc-900 disabled:opacity-45 flex items-center gap-1 transition"
                    title="生成一道无选项微变式题，检验是否真正掌握"
                  >
                    <ShieldCheck className="w-3.5 h-3.5 text-emerald-600" />
                    <span>无提示验真</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => handleGenerateExercise('choice')}
                    disabled={loading || !session}
                    className="text-[11px] px-2.5 py-1 rounded-lg border border-zinc-200/80 bg-zinc-50/70 text-zinc-600 hover:bg-zinc-100 hover:text-zinc-900 disabled:opacity-45 flex items-center gap-1 transition"
                    title="根据当前易错点生成一道概念辨析选择题"
                  >
                    <Sparkles className="w-3.5 h-3.5 text-amber-500" />
                    <span>诊断选择</span>
                  </button>
                </div>
                <div className="flex items-center gap-2">
                  <span className="hidden sm:inline text-[11px] text-zinc-400">Enter 发送</span>
                  <button
                    onClick={() => sendMessage()}
                    disabled={loading || !input.trim()}
                    className="w-8 h-8 rounded-xl bg-zinc-900 text-white hover:bg-zinc-800 disabled:bg-zinc-200 disabled:text-zinc-400 flex items-center justify-center shrink-0 transition"
                    title="发送"
                  >
                    <ArrowUp className="w-4 h-4" />
                  </button>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* 右侧学习诊断与掌握记录边栏 */}
      {showSidebar && session && (
        <aside className="hidden lg:block w-[356px] xl:w-[384px] shrink-0 border-l border-zinc-200/75 bg-white h-full overflow-hidden">
          <CognitiveTwinPanel twin={session.twin} ontology={ontology} />
        </aside>
      )}
    </div>
  );
}
