import { useEffect, useState } from 'react';
import { BookOpen, ClipboardCheck, FlaskConical, GraduationCap, Network } from 'lucide-react';
import { api } from './api';
import { BlindExamLab } from './components/BlindExamLab';
import { CalculusClassroom } from './components/CalculusClassroom';
import { MaterialCompare } from './components/MaterialCompare';
import { OntologyAndConfig } from './components/OntologyAndConfig';
import type {
  CalculusOntology,
  StudentArchetype,
  TeachingMaterial,
  TeachingSessionPublic,
} from './types';

type TabId = 'classroom' | 'exam' | 'materials' | 'ontology';

export default function App() {
  const [tab, setTab] = useState<TabId>('classroom');
  const [health, setHealth] = useState<{ llm_mode: string; model: string } | null>(null);
  const [ontology, setOntology] = useState<CalculusOntology | null>(null);
  const [archetypes, setArchetypes] = useState<StudentArchetype[]>([]);
  const [materials, setMaterials] = useState<TeachingMaterial[]>([]);
  const [session, setSession] = useState<TeachingSessionPublic | null>(null);

  async function bootstrap() {
    const [h, ont, archs, mats] = await Promise.all([
      api.health(),
      api.getOntology(),
      api.listArchetypes(),
      api.listMaterials(),
    ]);
    setHealth(h);
    setOntology(ont);
    setArchetypes(archs);
    setMaterials(mats);
    if (!session) {
      const initial = await api.createSession({
        mode: 'simulated',
        archetype_id: archs[0]?.id || 'stu_lim_chain',
        material_id: mats[1]?.id || mats[0]?.id || 'mat_intuition',
      });
      setSession(initial);
    }
  }

  useEffect(() => {
    bootstrap();
  }, []);

  async function refreshMaterials() {
    setMaterials(await api.listMaterials());
  }

  async function refreshArchetypes() {
    setArchetypes(await api.listArchetypes());
  }

  async function refreshHealth() {
    setHealth(await api.health());
  }

  const tabs: { id: TabId; label: string; icon: any }[] = [
    { id: 'classroom', label: '微积分教学教室', icon: BookOpen },
    { id: 'exam', label: '盲测考试与成绩预测', icon: ClipboardCheck },
    { id: 'materials', label: '教学材料对比实验', icon: FlaskConical },
    { id: 'ontology', label: '知识地图与模型配置', icon: Network },
  ];

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <header className="sticky top-0 z-20 bg-white/95 backdrop-blur border-b border-slate-200">
        <div className="max-w-[1440px] mx-auto px-4 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <div className="w-9 h-9 rounded-xl bg-indigo-600 text-white flex items-center justify-center shadow-sm">
              <GraduationCap className="w-5 h-5" />
            </div>
            <div>
              <h1 className="text-sm md:text-base font-bold text-slate-900 leading-tight">
                一元微积分认知数字孪生教学与盲测评测系统
              </h1>
              <p className="text-[11px] text-slate-500">
                学科结构化先验 · 双轨协同演化 · Open Learner Model · 双模式成绩预测
              </p>
            </div>
          </div>

          <nav className="flex flex-wrap items-center gap-1 bg-slate-100 p-1 rounded-xl">
            {tabs.map((t) => {
              const Icon = t.icon;
              return (
                <button
                  key={t.id}
                  onClick={() => setTab(t.id)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-medium flex items-center gap-1.5 transition ${
                    tab === t.id ? 'bg-white text-indigo-700 shadow-sm' : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  <Icon className="w-3.5 h-3.5" /> {t.label}
                </button>
              );
            })}
          </nav>

          {health && (
            <div className="text-xs px-3 py-1.5 rounded-full border border-slate-200 bg-slate-50 text-slate-700">
              {health.llm_mode === 'live' ? `在线模型：${health.model}` : '离线演示模式（Mock）'}
            </div>
          )}
        </div>
      </header>

      <main className="max-w-[1440px] mx-auto px-4 py-5">
        {!ontology ? (
          <div className="text-center text-slate-500 py-16 text-sm">正在加载一元微积分知识地图与教学环境…</div>
        ) : (
          <>
            {tab === 'classroom' && (
              <CalculusClassroom
                ontology={ontology}
                archetypes={archetypes}
                materials={materials}
                session={session}
                onSessionChange={setSession}
                onArchetypesRefresh={refreshArchetypes}
                onGoToExam={() => setTab('exam')}
              />
            )}
            {tab === 'exam' && <BlindExamLab ontology={ontology} session={session} />}
            {tab === 'materials' && (
              <MaterialCompare
                materials={materials}
                archetypes={archetypes}
                onMaterialsRefresh={refreshMaterials}
              />
            )}
            {tab === 'ontology' && (
              <OntologyAndConfig ontology={ontology} onConfigSaved={refreshHealth} />
            )}
          </>
        )}
      </main>
    </div>
  );
}
