import { useEffect, useMemo, useState } from 'react';
import { CheckCircle2, Network, Search, Settings, ShieldAlert, ShieldCheck } from 'lucide-react';
import { api } from '../api';
import type { CalculusOntology, CognitiveTwinState } from '../types';
import { CalculusDagGraph } from './CalculusDagGraph';

interface Props {
  ontology: CalculusOntology;
  twin?: CognitiveTwinState | null;
  onConfigSaved: () => void;
}

export function OntologyAndConfig({ ontology, twin, onConfigSaved }: Props) {
  const [subTab, setSubTab] = useState<'kcs' | 'miscs' | 'llm'>('kcs');
  const [miscQuery, setMiscQuery] = useState('');
  const [miscModule, setMiscModule] = useState('ALL');
  const [cfg, setCfg] = useState<any>(null);
  const [provider, setProvider] = useState('deepseek');
  const [apiKey, setApiKey] = useState('');
  const [baseUrl, setBaseUrl] = useState('');
  const [model, setModel] = useState('');
  const [fastModel, setFastModel] = useState('');
  const [persistEnv, setPersistEnv] = useState(true);
  const [statusMsg, setStatusMsg] = useState('');

  useEffect(() => {
    api.getConfig().then((c) => {
      setCfg(c);
      setProvider(c.llm.provider);
      setBaseUrl(c.llm.base_url);
      setModel(c.llm.model);
      setFastModel(c.llm.fast_model || '');
    });
  }, []);

  const kcMap = useMemo(() => Object.fromEntries(ontology.kcs.map((k) => [k.id, k])), [ontology.kcs]);

  const filteredMiscs = useMemo(() => {
    const q = miscQuery.trim().toLowerCase();
    return ontology.misconceptions.filter((m) => {
      const kc = kcMap[m.kc_id];
      if (miscModule !== 'ALL' && kc?.module !== miscModule) return false;
      if (!q) return true;
      return (
        m.name.toLowerCase().includes(q) ||
        m.error_manifestation.toLowerCase().includes(q) ||
        m.remediation_hint.toLowerCase().includes(q) ||
        (kc?.name.toLowerCase().includes(q) ?? false)
      );
    });
  }, [ontology.misconceptions, kcMap, miscQuery, miscModule]);

  async function saveCfg() {
    setStatusMsg('正在保存配置…');
    try {
      const next = await api.updateConfig({
        provider,
        api_key: apiKey || undefined,
        base_url: baseUrl,
        model,
        fast_model: fastModel,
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
    <div className="space-y-4 animate-fade-up">
      <div className="flex flex-wrap gap-1.5 bg-white border border-zinc-200/80 rounded-2xl p-1.5 shadow-2xs w-fit">
        {[
          { id: 'kcs', label: `微积分知识图谱 (${ontology.kcs.length})`, icon: Network },
          { id: 'miscs', label: `经典误解大脑 (${ontology.misconceptions.length})`, icon: ShieldAlert },
          { id: 'llm', label: '模型接口配置', icon: Settings },
        ].map((t) => {
          const Icon = t.icon;
          return (
            <button
              key={t.id}
              onClick={() => setSubTab(t.id as any)}
              className={`px-3.5 py-1.5 rounded-xl text-xs font-medium flex items-center gap-1.5 transition ${
                subTab === t.id
                  ? 'bg-zinc-900 text-white shadow-2xs'
                  : 'text-zinc-600 hover:bg-zinc-100 hover:text-zinc-900'
              }`}
            >
              <Icon className="w-3.5 h-3.5" /> {t.label}
            </button>
          );
        })}
      </div>

      {subTab === 'kcs' && <CalculusDagGraph ontology={ontology} twin={twin} />}

      {subTab === 'miscs' && (
        <div className="space-y-3">
          <div className="flex flex-wrap items-center gap-2.5 bg-white border border-zinc-200/80 rounded-2xl p-3 shadow-2xs">
            <div className="relative flex-1 min-w-[220px]">
              <Search className="w-3.5 h-3.5 text-zinc-400 absolute left-3 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={miscQuery}
                onChange={(e) => setMiscQuery(e.target.value)}
                placeholder="搜索误解名称、知识点、典型错因或反例思路…"
                className="w-full pl-8 pr-3 py-1.5 text-xs rounded-xl border border-zinc-200 bg-zinc-50/70 text-zinc-800 focus:outline-none focus:border-zinc-400 focus:bg-white transition"
              />
            </div>
            <select
              value={miscModule}
              onChange={(e) => setMiscModule(e.target.value)}
              className="text-xs px-3 py-1.5 rounded-xl border border-zinc-200 bg-zinc-50/70 text-zinc-700 focus:outline-none focus:border-zinc-400"
            >
              <option value="ALL">全部章节（{ontology.modules.length} 章）</option>
              {ontology.modules.map((mod) => (
                <option key={mod} value={mod}>
                  {mod}
                </option>
              ))}
            </select>
            <span className="text-[11px] text-zinc-400 tabular-nums px-1">
              显示 {filteredMiscs.length} / {ontology.misconceptions.length}
            </span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
            {filteredMiscs.map((m) => {
              const ev = twin?.misconceptions?.[m.id];
              const kc = kcMap[m.kc_id];
              const isCleared = ev?.status === 'cleared' || ev?.status === 'resolved';
              const isActive = ev?.status === 'confirmed' || ev?.status === 'suspected';
              return (
                <div
                  key={m.id}
                  className={`bg-white border rounded-2xl p-4 shadow-2xs space-y-2 text-xs transition ${
                    isActive
                      ? 'border-rose-200/90'
                      : isCleared
                      ? 'border-emerald-200/90'
                      : 'border-zinc-200/80 hover:border-zinc-300'
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <span className="font-semibold text-zinc-900 leading-snug">{m.name}</span>
                    {isCleared ? (
                      <span className="inline-flex items-center gap-0.5 text-[10px] px-1.5 py-0.5 rounded-md bg-emerald-50 text-emerald-700 border border-emerald-200 shrink-0">
                        <ShieldCheck className="w-3 h-3" /> 已排雷
                      </span>
                    ) : isActive ? (
                      <span className="text-[10px] px-1.5 py-0.5 rounded-md bg-rose-50 text-rose-700 border border-rose-200 shrink-0">
                        {ev?.status === 'confirmed' ? '活跃误解' : '疑似'}
                      </span>
                    ) : null}
                  </div>
                  <div className="text-[11px] text-zinc-400 truncate">
                    {kc ? `${kc.module} · ${kc.name}` : m.kc_id}
                  </div>
                  <div className="text-zinc-600 leading-relaxed">
                    <span className="font-medium text-zinc-800">触发：</span>
                    {m.trigger_condition}
                  </div>
                  <div className="text-rose-700/90 leading-relaxed">
                    <span className="font-medium">错因：</span>
                    {m.error_manifestation}
                  </div>
                  <div className="text-emerald-700/90 leading-relaxed">
                    <span className="font-medium">反例：</span>
                    {m.remediation_hint}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {subTab === 'llm' && cfg && (
        <div className="bg-white border border-zinc-200/80 rounded-2xl p-6 shadow-2xs max-w-2xl space-y-5 text-xs">
          <div className="flex items-center justify-between gap-3 pb-3 border-b border-zinc-100">
            <div>
              <h3 className="text-sm font-semibold text-zinc-900">大模型连接设置</h3>
              <p className="text-[11px] text-zinc-500 mt-0.5">
                支持 DeepSeek / OpenAI / Gemini / Anthropic / OpenRouter 及本地兼容接口
              </p>
            </div>
            <span
              className={`px-2.5 py-1 rounded-full text-[11px] font-medium shrink-0 ${
                cfg.llm.is_live
                  ? 'bg-emerald-50 text-emerald-700 border border-emerald-200/80'
                  : 'bg-amber-50 text-amber-700 border border-amber-200/80'
              }`}
            >
              {cfg.llm.is_live ? `在线 · ${cfg.llm.model}` : '离线演示模式'}
            </span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
            <div>
              <label className="block text-zinc-600 font-medium mb-1">服务商 Provider</label>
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
                className="w-full border border-zinc-200 rounded-xl px-3 py-2 bg-zinc-50/70 text-zinc-800 focus:outline-none focus:border-zinc-400 focus:bg-white transition"
              >
                {cfg.providers.map((p: string) => (
                  <option key={p} value={p}>
                    {p}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="block text-zinc-600 font-medium mb-1">主教学模型 Model</label>
              <input
                value={model}
                onChange={(e) => setModel(e.target.value)}
                className="w-full border border-zinc-200 rounded-xl px-3 py-2 bg-zinc-50/70 text-zinc-800 focus:outline-none focus:border-zinc-400 focus:bg-white transition"
              />
            </div>
            <div className="md:col-span-2">
              <label className="block text-zinc-600 font-medium mb-1">
                快速辅助模型 Fast Model（可选，用于后台证据提取与 L3 上下文压缩，留空则复用主模型）
              </label>
              <input
                value={fastModel}
                onChange={(e) => setFastModel(e.target.value)}
                placeholder="例如：gpt-4o-mini / gemini-2.5-flash / deepseek-chat"
                className="w-full border border-zinc-200 rounded-xl px-3 py-2 bg-zinc-50/70 text-zinc-800 placeholder:text-zinc-400 focus:outline-none focus:border-zinc-400 focus:bg-white transition"
              />
            </div>
            <div className="md:col-span-2">
              <label className="block text-zinc-600 font-medium mb-1">Base URL</label>
              <input
                value={baseUrl}
                onChange={(e) => setBaseUrl(e.target.value)}
                className="w-full border border-zinc-200 rounded-xl px-3 py-2 bg-zinc-50/70 text-zinc-800 focus:outline-none focus:border-zinc-400 focus:bg-white transition"
              />
            </div>
            <div className="md:col-span-2">
              <label className="block text-zinc-600 font-medium mb-1">
                API Key（当前已保存：{cfg.llm.api_key_masked || '未填写'}，留空则保持不变）
              </label>
              <input
                type="password"
                value={apiKey}
                onChange={(e) => setApiKey(e.target.value)}
                placeholder="输入新的 API Key…"
                className="w-full border border-zinc-200 rounded-xl px-3 py-2 bg-zinc-50/70 text-zinc-800 placeholder:text-zinc-400 focus:outline-none focus:border-zinc-400 focus:bg-white transition"
              />
            </div>
          </div>

          <label className="flex items-center gap-2 text-zinc-600 cursor-pointer">
            <input
              type="checkbox"
              checked={persistEnv}
              onChange={(e) => setPersistEnv(e.target.checked)}
              className="rounded border-zinc-300"
            />
            同步持久化到本地 `.env` 文件
          </label>

          <div className="flex gap-2">
            <button
              onClick={saveCfg}
              className="px-4 py-2 rounded-xl bg-zinc-900 text-white font-medium hover:bg-zinc-800 transition"
            >
              保存配置
            </button>
            <button
              onClick={testConn}
              className="px-4 py-2 rounded-xl border border-zinc-200 text-zinc-700 hover:bg-zinc-50 flex items-center gap-1.5 transition"
            >
              <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600" /> 测试连通性
            </button>
          </div>
          {statusMsg && (
            <div className="text-zinc-700 bg-zinc-50 border border-zinc-200/80 rounded-xl px-3.5 py-2.5">
              {statusMsg}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
