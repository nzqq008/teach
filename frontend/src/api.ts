import type {
  BlindEvalReport,
  CalculusOntology,
  MaterialComparisonReport,
  StudentArchetype,
  TeachingMaterial,
  TeachingSessionPublic,
} from './types';

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `HTTP ${res.status}`);
  }
  return res.json();
}

export const api = {
  health: () => req<{ ok: boolean; system: string; llm_mode: string; model: string }>('/api/health'),
  getConfig: () => req<any>('/api/config'),
  updateConfig: (body: any) =>
    req<any>('/api/config', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  testConfig: () => req<any>('/api/config/test', { method: 'POST' }),

  getOntology: () => req<CalculusOntology>('/api/calculus/ontology'),
  listArchetypes: () => req<StudentArchetype[]>('/api/students/archetypes'),
  createArchetype: (body: {
    name: string;
    tagline: string;
    background: string;
    learning_style: string;
    learning_rate: number;
    mastery: Record<string, number>;
    misconceptions: Record<string, number>;
    opening_topics: string[];
  }) =>
    req<StudentArchetype>('/api/students/archetypes', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  listSessions: () => req<TeachingSessionPublic[]>('/api/sessions'),
  getSession: (sessionId: string) => req<TeachingSessionPublic>(`/api/sessions/${sessionId}`),
  listMaterials: () => req<TeachingMaterial[]>('/api/materials'),
  addMaterialText: (body: { name: string; style: string; description: string; content: string }) =>
    req<TeachingMaterial>('/api/materials/text', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  uploadMaterialFile: (file: File, style = '自定义教案') => {
    const fd = new FormData();
    fd.append('file', file);
    fd.append('style', style);
    return req<TeachingMaterial>('/api/materials/upload', { method: 'POST', body: fd });
  },
  compileMaterial: (materialId: string) =>
    req<TeachingMaterial>(`/api/materials/${materialId}/compile`, { method: 'POST' }),

  createSession: (body: {
    mode: 'simulated' | 'human';
    archetype_id?: string;
    human_name?: string;
    material_id: string;
  }) =>
    req<TeachingSessionPublic>('/api/sessions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),

  stepSession: (sessionId: string, body: { human_message?: string; steps?: number }) =>
    req<TeachingSessionPublic>(`/api/sessions/${sessionId}/step`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),

  stepSessionStream: async (
    sessionId: string,
    body: { human_message?: string; steps?: number },
    onEvent: (ev: any) => void
  ): Promise<void> => {
    const res = await fetch(`/api/sessions/${sessionId}/step/stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    if (!res.ok || !res.body) {
      const text = await res.text();
      throw new Error(text || `HTTP ${res.status}`);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let buffer = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split('\n\n');
      buffer = parts.pop() || '';
      for (const block of parts) {
        for (const line of block.split('\n')) {
          const trimmed = line.trim();
          if (!trimmed.startsWith('data:')) continue;
          const raw = trimmed.slice(5).trim();
          if (!raw) continue;
          const ev = JSON.parse(raw);
          if (ev.event === 'error') throw new Error(ev.message || '流式生成失败');
          onEvent(ev);
        }
      }
    }
  },

  generateExercise: (sessionId: string, body: { mode?: 'auto' | 'verify' | 'probe' } = {}) =>
    req<TeachingSessionPublic>(`/api/sessions/${sessionId}/exercise/generate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),

  submitExercise: (sessionId: string, exerciseId: string, body: { answer?: string | null } = {}) =>
    req<TeachingSessionPublic>(`/api/sessions/${sessionId}/exercise/${exerciseId}/submit`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),

  evaluateSession: (
    sessionId: string,
    body: { human_answers?: Record<string, string>; include_pretest?: boolean }
  ) =>
    req<BlindEvalReport>(`/api/sessions/${sessionId}/evaluate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),

  compareMaterials: (body: { material_ids: string[]; archetype_ids: string[]; turns: number }) =>
    req<MaterialComparisonReport>('/api/experiments/compare-materials', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),

  compareDeepTutor: (body: { material_id: string; archetype_ids: string[]; turns: number }) =>
    req<MaterialComparisonReport>('/api/experiments/compare-deeptutor', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),

  runAblation: (body: {
    material_id: string;
    archetype_ids: string[];
    turns: number;
    variants: string[];
    focus_module?: string | null;
  }) =>
    req<MaterialComparisonReport>('/api/experiments/ablation', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),

  listExperiments: () => req<import('./types').ExperimentSummary[]>('/api/experiments'),
  getExperiment: (runId: string) => req<MaterialComparisonReport>(`/api/experiments/${runId}`),
  deleteExperiment: (runId: string) =>
    req<{ ok: boolean; run_id: string }>(`/api/experiments/${runId}`, { method: 'DELETE' }),
  reevaluateExperiment: (runId: string) =>
    req<MaterialComparisonReport>(`/api/experiments/${runId}/reevaluate`, { method: 'POST' }),
  listCourses: () => req<any[]>('/api/courses'),
  compileMaterialToCourse: (materialId: string, body: { course_name?: string; subject?: string; max_batches?: number } = {}) =>
    req<any>(`/api/materials/${materialId}/compile-course`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
};
