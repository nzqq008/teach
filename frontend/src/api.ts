import type {
  CalculusOntology,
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
  listSessions: () => req<TeachingSessionPublic[]>('/api/sessions'),
  getSession: (sessionId: string) => req<TeachingSessionPublic>(`/api/sessions/${sessionId}`),
  renameSession: (sessionId: string, title: string) =>
    req<TeachingSessionPublic>(`/api/sessions/${sessionId}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title }),
    }),
  deleteSession: (sessionId: string) =>
    req<{ ok: boolean; session_id: string }>(`/api/sessions/${sessionId}`, {
      method: 'DELETE',
    }),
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

  createSession: (body: { human_name?: string; material_id: string }) =>
    req<TeachingSessionPublic>('/api/sessions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),

  stepSession: (sessionId: string, body: { human_message: string }) =>
    req<TeachingSessionPublic>(`/api/sessions/${sessionId}/step`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),

  stepSessionStream: async (
    sessionId: string,
    body: { human_message: string },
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

  generateExercise: (
    sessionId: string,
    body: { mode?: 'auto' | 'verify' | 'probe'; question_type?: 'auto' | 'choice' | 'symbolic' } = {}
  ) =>
    req<TeachingSessionPublic>(`/api/sessions/${sessionId}/exercise/generate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),

  submitExercise: (sessionId: string, exerciseId: string, body: { answer: string }) =>
    req<TeachingSessionPublic>(`/api/sessions/${sessionId}/exercise/${exerciseId}/submit`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),

  submitExerciseStream: async (
    sessionId: string,
    exerciseId: string,
    body: { answer: string },
    onEvent: (ev: any) => void
  ): Promise<void> => {
    const res = await fetch(`/api/sessions/${sessionId}/exercise/${exerciseId}/submit/stream`, {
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
          if (ev.event === 'error') throw new Error(ev.message || '提交判题失败');
          onEvent(ev);
        }
      }
    }
  },

  listCourses: () => req<any[]>('/api/courses'),
  compileMaterialToCourse: (
    materialId: string,
    body: { course_name?: string; subject?: string; max_batches?: number } = {}
  ) =>
    req<any>(`/api/materials/${materialId}/compile-course`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
};
