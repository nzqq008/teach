import { useEffect, useState } from 'react';
import { BookOpen, GraduationCap, Settings2 } from 'lucide-react';
import { api } from './api';
import { CalculusClassroom } from './components/CalculusClassroom';
import { OntologyAndConfig } from './components/OntologyAndConfig';
import type {
  CalculusOntology,
  TeachingMaterial,
  TeachingSessionPublic,
} from './types';

type TabId = 'classroom' | 'settings';

export default function App() {
  const [tab, setTab] = useState<TabId>('classroom');
  const [health, setHealth] = useState<{ llm_mode: string; model: string } | null>(null);
  const [ontology, setOntology] = useState<CalculusOntology | null>(null);
  const [materials, setMaterials] = useState<TeachingMaterial[]>([]);
  const [session, setSession] = useState<TeachingSessionPublic | null>(null);

  async function bootstrap() {
    const [h, ont, mats] = await Promise.all([
      api.health(),
      api.getOntology(),
      api.listMaterials(),
    ]);
    setHealth(h);
    setOntology(ont);
    setMaterials(mats);
    if (!session) {
      const initial = await api.createSession({
        human_name: '学习者',
        material_id: mats[0]?.id || 'mat_tongji_structured',
      });
      setSession(initial);
    }
  }

  useEffect(() => {
    bootstrap();
  }, []);

  async function refreshHealth() {
    setHealth(await api.health());
  }

  return (
    <div className="min-h-screen bg-[#fafafa] text-zinc-900 flex flex-col">
      <header className="sticky top-0 z-20 h-13 bg-white/85 backdrop-blur-md border-b border-zinc-200/75">
        <div className="max-w-[1640px] h-full mx-auto px-5 flex items-center justify-between gap-4">
          <div className="flex items-center gap-2.5">
            <div className="w-7 h-7 rounded-lg bg-zinc-900 text-white flex items-center justify-center shadow-xs">
              <GraduationCap className="w-4 h-4" />
            </div>
            <div className="flex items-baseline gap-2">
              <span className="text-[14px] font-semibold tracking-tight text-zinc-900">ApexTutor</span>
              <span className="hidden sm:inline text-[11px] text-zinc-400 font-normal">微积分一对一智能导师</span>
            </div>
          </div>

          <nav className="flex items-center gap-0.5 bg-zinc-100/90 p-0.5 rounded-lg border border-zinc-200/60">
            <button
              onClick={() => setTab('classroom')}
              className={`px-3 py-1 rounded-md text-xs font-medium flex items-center gap-1.5 transition ${
                tab === 'classroom'
                  ? 'bg-white text-zinc-900 shadow-2xs'
                  : 'text-zinc-500 hover:text-zinc-800'
              }`}
            >
              <BookOpen className="w-3.5 h-3.5" /> 学习辅导
            </button>
            <button
              onClick={() => setTab('settings')}
              className={`px-3 py-1 rounded-md text-xs font-medium flex items-center gap-1.5 transition ${
                tab === 'settings'
                  ? 'bg-white text-zinc-900 shadow-2xs'
                  : 'text-zinc-500 hover:text-zinc-800'
              }`}
            >
              <Settings2 className="w-3.5 h-3.5" /> 知识图谱与设置
            </button>
          </nav>

          <div className="flex items-center gap-2">
            {health && (
              <div className="flex items-center gap-1.5 text-[11px] px-2.5 py-1 rounded-full border border-zinc-200/80 bg-white text-zinc-600">
                <span
                  className={`w-1.5 h-1.5 rounded-full ${
                    health.llm_mode === 'live' ? 'bg-emerald-500' : 'bg-amber-400'
                  }`}
                />
                <span className="max-w-[160px] truncate">
                  {health.llm_mode === 'live' ? health.model : '离线演示模式'}
                </span>
              </div>
            )}
          </div>
        </div>
      </header>

      <main className="flex-1 flex flex-col">
        {!ontology ? (
          <div className="flex-1 flex items-center justify-center text-slate-400 text-sm">
            正在加载微积分课程环境…
          </div>
        ) : tab === 'classroom' ? (
          <CalculusClassroom
            ontology={ontology}
            materials={materials}
            session={session}
            onSessionChange={setSession}
          />
        ) : (
          <div className="max-w-[1440px] w-full mx-auto px-5 py-6">
            <OntologyAndConfig ontology={ontology} twin={session?.twin} onConfigSaved={refreshHealth} />
          </div>
        )}
      </main>
    </div>
  );
}
