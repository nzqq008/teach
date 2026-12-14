import { useState } from 'react';
import { Award, CheckCircle2, ClipboardCheck, LineChart as LineIcon, XCircle } from 'lucide-react';
import {
  Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts';
import { api } from '../api';
import type { BlindEvalReport, CalculusOntology, TeachingSessionPublic } from '../types';
import { MarkdownView } from './MarkdownView';

interface Props {
  ontology: CalculusOntology;
  session: TeachingSessionPublic | null;
}

export function BlindExamLab({ ontology, session }: Props) {
  const [report, setReport] = useState<BlindEvalReport | null>(null);
  const [humanAnswers, setHumanAnswers] = useState<Record<string, string>>({});
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  async function runEval() {
    if (!session) return;
    setLoading(true);
    setError('');
    try {
      const rep = await api.evaluateSession(session.session_id, {
        human_answers: session.mode === 'human' ? humanAnswers : undefined,
        include_pretest: session.mode === 'simulated',
      });
      setReport(rep);
    } catch (e: any) {
      setError(e?.message || '盲测评测失败');
    } finally {
      setLoading(false);
    }
  }

  if (!session) {
    return (
      <div className="bg-white border border-slate-200 rounded-2xl p-8 text-center text-slate-500 text-sm">
        请先在「微积分教学教室」中创建课堂并进行若干轮对话，再回到此处开展期末盲测与成绩预测。
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <div className="bg-white border border-slate-200 rounded-2xl p-4 shadow-sm flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-base font-semibold text-slate-800 flex items-center gap-2">
            <ClipboardCheck className="w-5 h-5 text-indigo-600" />
            期末双盲考试与双模式成绩预测
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            当前会话：{session.student_name} · 已交互 {session.turn} 轮 · 教案：{session.material_name}
          </p>
        </div>
        <button
          onClick={runEval}
          disabled={loading}
          className="px-4 py-2 rounded-xl bg-indigo-600 text-white text-sm font-medium hover:bg-indigo-700 disabled:opacity-50 shadow-sm"
        >
          {loading ? '正在执行考试、方式A与方式B预测…' : session.mode === 'human' ? '提交试卷并对比教师预测' : '一键运行期末盲测与双模式预测'}
        </button>
      </div>

      {error && <div className="bg-rose-50 border border-rose-200 text-rose-700 text-xs rounded-xl px-4 py-2.5">{error}</div>}

      {/* 真人模式答题卡 */}
      {session.mode === 'human' && !report && (
        <div className="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm space-y-4">
          <div className="text-sm font-semibold text-slate-800">一元微积分标准期末试卷（共 12 题 · 满分 100 分）</div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {ontology.exam_questions.map((q) => (
              <div key={q.id} className="border border-slate-200 rounded-xl p-3.5 bg-slate-50/50 space-y-2">
                <div className="flex items-center justify-between text-xs text-slate-500">
                  <span className="font-semibold text-indigo-700">{q.id} · {q.title}</span>
                  <span>{q.points} 分</span>
                </div>
                <MarkdownView content={q.stem} />
                {q.question_type === 'choice' ? (
                  <div className="space-y-1">
                    {Object.entries(q.options).map(([k, v]) => (
                      <label key={k} className="flex items-center gap-2 text-xs text-slate-700 cursor-pointer">
                        <input
                          type="radio"
                          name={q.id}
                          checked={humanAnswers[q.id] === k}
                          onChange={() => setHumanAnswers((p) => ({ ...p, [q.id]: k }))}
                        />
                        <span className="flex items-center gap-1">
                          <b>{k}.</b> <MarkdownView content={v} inline />
                        </span>
                      </label>
                    ))}
                  </div>
                ) : (
                  <input
                    value={humanAnswers[q.id] || ''}
                    onChange={(e) => setHumanAnswers((p) => ({ ...p, [q.id]: e.target.value }))}
                    placeholder="填写数值或关于 x 的表达式，如 2*x*cos(x**2)"
                    className="w-full text-xs border border-slate-300 rounded-lg px-2.5 py-1.5 bg-white"
                  />
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* 盲测对比报告 */}
      {report && (
        <div className="space-y-4">
          <div className="bg-indigo-50/60 border border-indigo-100 rounded-2xl px-4 py-2.5 text-xs text-indigo-900 flex flex-wrap items-center justify-between gap-2">
            <span>
              <b>核心评测标准：</b>
              ① 考试预测精准度（真实考分 S* vs 教师预测 Ŝ_A / Ŝ_B）
              {report.profile_alignment
                ? ' · ② 认知孪生体画像相似度（教师推断 P̂_T vs 模拟学生真实 Profile P*_T）'
                : ' · 真人学生内在 Profile 不可直接量化，以客观考试预测精准度为核心依据'}
            </span>
          </div>

          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
            <div className="bg-white border border-slate-200 rounded-2xl p-4 shadow-sm">
              <div className="text-xs text-slate-500">① 学生真实考分 S*</div>
              <div className="text-2xl font-bold text-slate-900 mt-1">
                {report.score_comparison.true_score} <span className="text-xs font-normal text-slate-400">/ {report.score_comparison.max_score}</span>
              </div>
              {report.score_comparison.learning_gain !== null && (
                <div className="text-xs text-emerald-600 mt-1">
                  较前测 ({report.score_comparison.pretest_score}) 提升 {report.score_comparison.learning_gain >= 0 ? '+' : ''}{report.score_comparison.learning_gain} 分
                </div>
              )}
            </div>
            <div className="bg-white border border-indigo-200 rounded-2xl p-4 shadow-sm">
              <div className="text-xs text-indigo-700 font-medium">① 预测方式A（概率模型 Ŝ_A）</div>
              <div className="text-2xl font-bold text-indigo-700 mt-1">{report.score_comparison.mode_a_predicted_score}</div>
              <div className="text-xs text-slate-500 mt-1">
                总分差 {report.score_comparison.mode_a_abs_error} · 逐题命中 {Math.round(report.score_comparison.mode_a_item_agreement * 100)}% · Brier {report.score_comparison.mode_a_brier_score}
              </div>
            </div>
            <div className="bg-white border border-emerald-200 rounded-2xl p-4 shadow-sm">
              <div className="text-xs text-emerald-700 font-medium">① 预测方式B（孪生代考 Ŝ_B）</div>
              <div className="text-2xl font-bold text-emerald-700 mt-1">{report.score_comparison.mode_b_predicted_score}</div>
              <div className="text-xs text-slate-500 mt-1">
                总分差 {report.score_comparison.mode_b_abs_error} · 逐题一致率 {Math.round(report.score_comparison.mode_b_item_agreement * 100)}%
              </div>
            </div>
            <div className="bg-white border border-slate-200 rounded-2xl p-4 shadow-sm">
              <div className="text-xs text-slate-500">② 孪生体 vs 真实 Profile 相似度</div>
              {report.profile_alignment ? (
                <>
                  <div className="text-2xl font-bold text-slate-900 mt-1">
                    r = {report.profile_alignment.mastery_pearson} <span className="text-xs font-normal text-slate-500">MAE {report.profile_alignment.mastery_mae}</span>
                  </div>
                  <div className="text-xs text-slate-500 mt-1">
                    RMSE {report.profile_alignment.mastery_rmse} · 误解识别 F1={report.profile_alignment.misconception_f1} (P={report.profile_alignment.misconception_precision}/R={report.profile_alignment.misconception_recall})
                  </div>
                </>
              ) : (
                <div className="text-xs text-slate-500 mt-2">真人学生 Profile 无法直接量化，以左侧考试总分差与逐题一致率为准。</div>
              )}
            </div>
          </div>

          {/* 图表行：动态演化曲线 + 最终画像对齐 */}
          {report.profile_alignment && report.trajectory.length > 0 && (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <div className="bg-white border border-slate-200 rounded-2xl p-4 shadow-sm">
                <div className="text-xs font-semibold text-slate-700 mb-3 flex items-center gap-1.5">
                  <LineIcon className="w-4 h-4 text-indigo-600" /> 动态协同演化追踪曲线（P*_t vs P̂_t）
                </div>
                <div className="h-60">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={report.trajectory}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="turn" tick={{ fontSize: 11 }} />
                      <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <Line type="monotone" dataKey="true_mean_mastery" name="学生真实均值 P*_t" stroke="#0f172a" strokeWidth={2} />
                      <Line type="monotone" dataKey="inferred_mean_mastery" name="教师推断均值 P̂_t" stroke="#4f46e5" strokeWidth={2} />
                      <Line type="monotone" dataKey="mastery_mae" name="画像追踪误差 MAE" stroke="#e11d48" strokeDasharray="4 4" />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="bg-white border border-slate-200 rounded-2xl p-4 shadow-sm">
                <div className="text-xs font-semibold text-slate-700 mb-3 flex items-center gap-1.5">
                  <Award className="w-4 h-4 text-emerald-600" /> 期末 16 知识点画像对比（真实 vs 推断）
                </div>
                <div className="h-60">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={report.profile_alignment.kc_comparison}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="kc_id" tick={{ fontSize: 9 }} interval={1} angle={-20} textAnchor="end" height={45} />
                      <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <Bar dataKey="true_mastery" name="真实掌握度 P*_T" fill="#334155" radius={[3, 3, 0, 0]} />
                      <Bar dataKey="inferred_mastery" name="教师推断 P̂_T" fill="#6366f1" radius={[3, 3, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          )}

          {/* 逐题盲测明细表 */}
          <div className="bg-white border border-slate-200 rounded-2xl p-4 shadow-sm overflow-x-auto">
            <div className="text-xs font-semibold text-slate-700 mb-3">逐题盲测对比明细（真值 vs 方式A概率 vs 方式B孪生代考）</div>
            <table className="w-full text-xs text-left border-collapse">
              <thead>
                <tr className="bg-slate-50 text-slate-600 border-b border-slate-200">
                  <th className="p-2">题号</th><th className="p-2">考点</th><th className="p-2">标准答案</th>
                  <th className="p-2">真实作答</th><th className="p-2">方式A答对概率</th><th className="p-2">方式B代考作答</th>
                  <th className="p-2">主要风险误解</th>
                </tr>
              </thead>
              <tbody>
                {report.score_comparison.item_comparison.map((it) => (
                  <tr key={it.question_id} className="border-b border-slate-100 hover:bg-slate-50/70">
                    <td className="p-2 font-mono font-semibold text-indigo-700">{it.question_id}</td>
                    <td className="p-2 text-slate-800">{it.title}</td>
                    <td className="p-2 font-mono">{it.correct_answer}</td>
                    <td className="p-2">
                      <span className="inline-flex items-center gap-1">
                        {it.true_correct ? <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600" /> : <XCircle className="w-3.5 h-3.5 text-rose-500" />}
                        <span className="font-mono">{it.true_answer}</span>
                      </span>
                    </td>
                    <td className="p-2 font-mono text-indigo-700">{Math.round(it.mode_a_prob * 100)}%</td>
                    <td className="p-2">
                      <span className="inline-flex items-center gap-1">
                        {it.mode_b_correct ? <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600" /> : <XCircle className="w-3.5 h-3.5 text-rose-500" />}
                        <span className="font-mono">{it.mode_b_answer}</span>
                      </span>
                    </td>
                    <td className="p-2 text-amber-700">{it.dominant_risk_misconception || '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
