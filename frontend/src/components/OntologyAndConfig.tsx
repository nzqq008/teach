import { useEffect, useState } from 'react';
import { BookMarked, CheckCircle2, Network, Settings, ShieldAlert } from 'lucide-react';
import { api } from '../api';
import type { CalculusOntology } from '../types';
import { MarkdownView } from './MarkdownView';

interface Props {
  ontology: CalculusOntology;
  onConfigSaved: () => void;
}

export function OntologyAndConfig({ ontology, onConfigSaved }: Props) {
  const [subTab, setSubTab] = useState<'kcs' | 'miscs' | 'exam' | 'llm'>('kcs');
  const [cfg, setCfg] = useState<any>(null);
  const [provider, setProvider] = useState('deepseek');
  const [apiKey, setApiKey] = useState('');
  const [baseUrl, setBaseUrl] = useState('');
  const [model, setModel] = useState('');
  const [persistEnv, setPersistEnv] = useState(true);
  const [statusMsg, setStatusMsg] = useState('');

  useEffect(() => {
    api.getConfig().then((c) => {
      setCfg(c);
      setProvider(c.llm.provider);
      setBaseUrl(c.llm.base_url);
      setModel(c.llm.model);
    });
  }, []);

  async function saveCfg() {
    setStatusMsg('正在保存配置…');
    try {
      const next = await api.updateConfig({
        provider,
        api_key: apiKey || undefined,
        base_url: baseUrl,
        model,
        persist_env: persistEnv,
      });
      setCfg(next);
      setApiKey('');
      setStatusMsg('模型配置已保存并生效。');
      onConfigSaved();
    } catch (e: any) {
      setStatusMsg(`保存失败：${e?.message}`);
    }
  }

  async function testConn() {
    setStatusMsg('正在测试模型连通性…');
    try {
      const r = await api.testConfig();
      setStatusMsg(r.ok ? `连通成功（模式：${r.mode}，模型：${r.model}）` : `测试异常：${JSON.stringify(r)}`);
    } catch (e: any) {
      setStatusMsg(`连接失败：${e?.message}`);
    }
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap gap-2 bg-white border border-slate-200 rounded-2xl p-2 shadow-sm">
        {[
          { id: 'kcs', label: `微积分知识点 DAG (${ontology.kcs.length})`, icon: Network },
          { id: 'miscs', label: `经典误解库 (${ontology.misconceptions.length})`, icon: ShieldAlert },
          { id: 'exam', label: `标准化试卷库 (${ontology.exam_questions.length})`, icon: BookMarked },
          { id: 'llm', label: '大模型接口配置', icon: Settings },
        ].map((t) => {
          const Icon = t.icon;
          return (
            <button
              key={t.id}
              onClick={() => setSubTab(t.id as any)}
              className={`px-3.5 py-2 rounded-xl text-xs font-medium flex items-center gap-1.5 transition ${
                subTab === t.id ? 'bg-indigo-600 text-white shadow-sm' : 'text-slate-600 hover:bg-slate-100'
              }`}
            >
              <Icon className="w-3.5 h-3.5" /> {t.label}
            </button>
          );
        })}
      </div>

      {subTab === 'kcs' && (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {ontology.modules.map((mod) => (
            <div key={mod} className="bg-white border border-slate-200 rounded-2xl p-4 shadow-sm space-y-2.5">
              <div className="text-sm font-semibold text-indigo-700 border-b border-slate-100 pb-2">{mod}</div>
              {ontology.kcs.filter((k) => k.module === mod).map((kc) => (
                <div key={kc.id} className="p-3 rounded-xl bg-slate-50 border border-slate-200/70 space-y-1">
                  <div className="flex items-center justify-between text-xs font-semibold text-slate-800">
                    <span>{kc.name}</span>
                    <span className="font-mono text-[10px] text-slate-400">{kc.id}</span>
                  </div>
                  <div className="text-xs text-slate-600">{kc.description}</div>
                  {kc.prerequisites.length > 0 && (
                    <div className="text-[11px] text-indigo-600">强先修：{kc.prerequisites.join('、')}</div>
                  )}
                  {kc.soft_prerequisites && kc.soft_prerequisites.length > 0 && (
                    <div className="text-[11px] text-slate-500">弱先修/衔接：{kc.soft_prerequisites.join('、')}</div>
                  )}
                  {kc.authority_sources && kc.authority_sources.length > 0 && (
                    <div className="flex flex-wrap gap-1 pt-0.5">
                      {kc.authority_sources.map((src) => (
                        <span key={src} className="text-[10px] px-1.5 py-0.5 rounded bg-emerald-50 text-emerald-700 border border-emerald-200/70">
                          {src}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              ))}
            </div>
          ))}
        </div>
      )}

      {subTab === 'miscs' && (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
          {ontology.misconceptions.map((m) => (
            <div key={m.id} className="bg-white border border-slate-200 rounded-2xl p-3.5 shadow-sm space-y-1.5 text-xs">
              <div className="flex items-center justify-between gap-2">
                <span className="font-semibold text-slate-800">{m.name}</span>
                <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-amber-50 text-amber-800 border border-amber-200">
                  {m.kc_id}
                </span>
              </div>
              <div className="text-slate-600"><b>触发：</b>{m.trigger_condition}</div>
              <div className="text-rose-700"><b>典型错误：</b>{m.error_manifestation}</div>
              <div className="text-emerald-700"><b>纠偏思路：</b>{m.remediation_hint}</div>
            </div>
          ))}
        </div>
      )}

      {subTab === 'exam' && (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {ontology.exam_questions.map((q) => (
            <div key={q.id} className="bg-white border border-slate-200 rounded-2xl p-4 shadow-sm space-y-2 text-xs">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-indigo-700">{q.id} · {q.title}（{q.module}）</span>
                <span className="text-slate-500">{q.points} 分 · 难度 b={q.difficulty}</span>
              </div>
              <MarkdownView content={q.stem} />
              <div className="text-slate-600">
                <b>标准答案：</b><span className="font-mono text-emerald-700">{q.correct_answer}</span> · <b>Q-Matrix：</b>
                {Object.entries(q.q_matrix).map(([k, v]) => `${k}(${v})`).join(', ')}
              </div>
              <div className="text-slate-500 bg-slate-50 rounded-lg p-2"><MarkdownView content={q.solution_steps} /></div>
            </div>
          ))}
        </div>
      )}

      {subTab === 'llm' && cfg && (
        <div className="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm max-w-2xl space-y-4 text-xs">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-800">大模型连接设置（支持 DeepSeek / OpenAI / 本地兼容接口）</h3>
            <span className={`px-2 py-0.5 rounded-full font-medium ${cfg.llm.is_live ? 'bg-emerald-50 text-emerald-700' : 'bg-amber-50 text-amber-700'}`}>
              {cfg.llm.is_live ? `在线模型 (${cfg.llm.model})` : '当前为离线演示模式'}
            </span>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            <div>
              <label className="block text-slate-600 mb-1">服务商 Provider</label>
              <select
                value={provider}
                onChange={(e) => {
                  const p = e.target.value;
                  setProvider(p);
                  if (cfg.provider_defaults[p]) {
                    setBaseUrl(cfg.provider_defaults[p].base_url);
                    setModel(cfg.provider_defaults[p].model);
                  }
                }}
                className="w-full border border-slate-200 rounded-xl px-3 py-2 bg-slate-50"
              >
                {cfg.providers.map((p: string) => <option key={p} value={p}>{p}</option>)}
              </select>
            </div>
            <div>
              <label className="block text-slate-600 mb-1">模型名称 Model</label>
              <input value={model} onChange={(e) => setModel(e.target.value)} className="w-full border border-slate-200 rounded-xl px-3 py-2 bg-slate-50" />
            </div>
            <div className="md:col-span-2">
              <label className="block text-slate-600 mb-1">Base URL</label>
              <input value={baseUrl} onChange={(e) => setBaseUrl(e.target.value)} className="w-full border border-slate-200 rounded-xl px-3 py-2 bg-slate-50" />
            </div>
            <div className="md:col-span-2">
              <label className="block text-slate-600 mb-1">
                API Key（当前已保存：{cfg.llm.api_key_masked || '未填写'}，留空则保持不变）
              </label>
              <input
                type="password"
                value={apiKey}
                onChange={(e) => setApiKey(e.target.value)}
                placeholder="输入新的 API Key…"
                className="w-full border border-slate-200 rounded-xl px-3 py-2 bg-slate-50"
              />
            </div>
          </div>
          <label className="flex items-center gap-2 text-slate-600">
            <input type="checkbox" checked={persistEnv} onChange={(e) => setPersistEnv(e.target.checked)} />
            同步持久化到本地 `.env` 文件
          </label>
          <div className="flex gap-2">
            <button onClick={saveCfg} className="px-4 py-2 rounded-xl bg-indigo-600 text-white font-medium hover:bg-indigo-700">保存配置</button>
            <button onClick={testConn} className="px-4 py-2 rounded-xl border border-slate-200 text-slate-700 hover:bg-slate-50 flex items-center gap-1">
              <CheckCircle2 className="w-3.5 h-3.5" /> 测试连通性
            </button>
          </div>
          {statusMsg && <div className="text-indigo-700 bg-indigo-50 border border-indigo-200 rounded-xl px-3 py-2">{statusMsg}</div>}
        </div>
      )}
    </div>
  );
}
