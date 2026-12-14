import { useState } from 'react';
import { UserPlus, X } from 'lucide-react';
import { api } from '../api';
import type { CalculusOntology, StudentArchetype } from '../types';

interface Props {
  ontology: CalculusOntology;
  onClose: () => void;
  onCreated: (arch: StudentArchetype) => void;
}

export function StudentProfileModal({ ontology, onClose, onCreated }: Props) {
  const [name, setName] = useState('');
  const [tagline, setTagline] = useState('');
  const [background, setBackground] = useState('大一理工科学生，刚学完一元微积分基础。');
  const [learningStyle, setLearningStyle] = useState('偏好具体反例与分步推导。');
  const [learningRate, setLearningRate] = useState(0.26);
  const [openingTopic, setOpeningTopic] = useState(
    '老师，我在算 $\\lim_{x \\to 0} \\frac{\\tan x - \\sin x}{x^3}$ 时总是容易算错，能帮我看看吗？'
  );
  const [mastery, setMastery] = useState<Record<string, number>>(() =>
    Object.fromEntries(ontology.kcs.map((k) => [k.id, 0.5]))
  );
  const [selectedMiscs, setSelectedMiscs] = useState<Record<string, number>>({
    M03_equiv_infinitesimal_in_sum: 0.85,
  });
  const [saving, setSaving] = useState(false);
  const [err, setErr] = useState('');

  function applyPreset(val: number) {
    setMastery(Object.fromEntries(ontology.kcs.map((k) => [k.id, val])));
  }

  function toggleMisc(mid: string) {
    setSelectedMiscs((prev) => {
      const next = { ...prev };
      if (next[mid]) delete next[mid];
      else next[mid] = 0.82;
      return next;
    });
  }

  async function handleSubmit() {
    if (!name.trim()) {
      setErr('请填写模拟学生姓名');
      return;
    }
    setSaving(true);
    setErr('');
    try {
      const arch = await api.createArchetype({
        name: name.trim(),
        tagline: tagline.trim() || '自定义微积分模拟学生',
        background,
        learning_style: learningStyle,
        learning_rate: learningRate,
        mastery,
        misconceptions: selectedMiscs,
        opening_topics: openingTopic.trim() ? [openingTopic.trim()] : [],
      });
      onCreated(arch);
    } catch (e: any) {
      setErr(e?.message || '创建模拟学生失败');
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="fixed inset-0 z-50 bg-slate-900/40 flex items-center justify-center p-4">
      <div className="bg-white border border-slate-200 rounded-2xl shadow-xl w-full max-w-3xl max-h-[88vh] flex flex-col">
        <div className="px-5 py-3.5 border-b border-slate-100 flex items-center justify-between">
          <div className="flex items-center gap-2 text-indigo-700 font-semibold text-sm">
            <UserPlus className="w-4 h-4" /> 新增自定义模拟学生 Profile（隐藏真值 P*₀）
          </div>
          <button onClick={onClose} className="text-slate-400 hover:text-slate-700"><X className="w-4 h-4" /></button>
        </div>

        <div className="p-5 overflow-y-auto space-y-4 text-xs">
          {err && <div className="bg-rose-50 border border-rose-200 text-rose-700 rounded-lg px-3 py-2">{err}</div>}

          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            <div>
              <label className="text-slate-600 font-medium block mb-1">学生姓名 / 代号 *</label>
              <input value={name} onChange={(e) => setName(e.target.value)} placeholder="如：王明（积分薄弱型）" className="w-full border border-slate-200 rounded-lg px-3 py-1.5" />
            </div>
            <div>
              <label className="text-slate-600 font-medium block mb-1">固有学习吸收率 η*：{Math.round(learningRate * 100)}%</label>
              <input type="range" min={0.1} max={0.45} step={0.02} value={learningRate} onChange={(e) => setLearningRate(Number(e.target.value))} className="w-full accent-indigo-600" />
            </div>
            <div>
              <label className="text-slate-600 font-medium block mb-1">一句话特点</label>
              <input value={tagline} onChange={(e) => setTagline(e.target.value)} placeholder="如：基础概念尚可，但换元积分常漏换限" className="w-full border border-slate-200 rounded-lg px-3 py-1.5" />
            </div>
            <div>
              <label className="text-slate-600 font-medium block mb-1">学习风格</label>
              <input value={learningStyle} onChange={(e) => setLearningStyle(e.target.value)} className="w-full border border-slate-200 rounded-lg px-3 py-1.5" />
            </div>
          </div>

          <div>
            <label className="text-slate-600 font-medium block mb-1">学习背景与开场提问</label>
            <input value={background} onChange={(e) => setBackground(e.target.value)} className="w-full border border-slate-200 rounded-lg px-3 py-1.5 mb-2" />
            <input value={openingTopic} onChange={(e) => setOpeningTopic(e.target.value)} placeholder="第一轮向微积分老师提出的问题" className="w-full border border-slate-200 rounded-lg px-3 py-1.5" />
          </div>

          <div>
            <div className="flex items-center justify-between mb-2">
              <span className="font-semibold text-slate-700">16 维知识点初始掌握度 M*₀</span>
              <div className="flex gap-1.5">
                <button onClick={() => applyPreset(0.32)} className="px-2 py-0.5 rounded bg-rose-50 text-rose-700 border border-rose-200">一键偏弱(32%)</button>
                <button onClick={() => applyPreset(0.55)} className="px-2 py-0.5 rounded bg-amber-50 text-amber-700 border border-amber-200">一键中等(55%)</button>
                <button onClick={() => applyPreset(0.80)} className="px-2 py-0.5 rounded bg-emerald-50 text-emerald-700 border border-emerald-200">一键较强(80%)</button>
              </div>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 bg-slate-50 p-3 rounded-xl border border-slate-100">
              {ontology.kcs.map((kc) => (
                <div key={kc.id} className="flex items-center gap-2">
                  <span className="w-28 truncate text-slate-700" title={kc.name}>{kc.name}</span>
                  <input type="range" min={0.1} max={0.95} step={0.05} value={mastery[kc.id] ?? 0.5} onChange={(e) => setMastery((p) => ({ ...p, [kc.id]: Number(e.target.value) }))} className="flex-1 accent-indigo-600" />
                  <span className="w-8 text-right font-mono text-slate-600">{Math.round((mastery[kc.id] ?? 0.5) * 100)}%</span>
                </div>
              ))}
            </div>
          </div>

          <div>
            <div className="font-semibold text-slate-700 mb-1.5">初始活跃误解陷阱（勾选后默认初始强度 0.82）</div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5 max-h-40 overflow-y-auto bg-slate-50 p-2.5 rounded-xl border border-slate-100">
              {ontology.misconceptions.map((m) => (
                <label key={m.id} className="flex items-center gap-1.5 cursor-pointer text-slate-700">
                  <input type="checkbox" checked={Boolean(selectedMiscs[m.id])} onChange={() => toggleMisc(m.id)} className="accent-rose-600" />
                  <span className="truncate" title={m.error_manifestation}>{m.name}</span>
                </label>
              ))}
            </div>
          </div>
        </div>

        <div className="px-5 py-3 border-t border-slate-100 flex justify-end gap-2">
          <button onClick={onClose} className="px-3.5 py-1.5 rounded-xl border border-slate-200 text-xs text-slate-600">取消</button>
          <button onClick={handleSubmit} disabled={saving} className="px-4 py-1.5 rounded-xl bg-indigo-600 text-white text-xs font-medium hover:bg-indigo-700 disabled:opacity-50">
            {saving ? '保存中...' : '保存并应用该模拟学生'}
          </button>
        </div>
      </div>
    </div>
  );
}
