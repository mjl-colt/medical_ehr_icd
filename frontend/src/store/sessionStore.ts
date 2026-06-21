import { create } from "zustand";

import { apiUrl } from "@/lib/api";
import { useChatStore } from "@/store/chatStore";
import type { SessionDTO } from "@/types";

const API_TIMEOUT_MS = 12_000;

async function fetchWithTimeout(input: string, init?: RequestInit): Promise<Response> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), API_TIMEOUT_MS);
  try {
    return await fetch(apiUrl(input), { ...init, signal: controller.signal });
  } catch (e) {
    if (e instanceof Error && e.name === "AbortError") {
      throw new Error(
        "无法连接后端（请求超时）。请确认已在 8000 端口启动：cd backend && .venv\\Scripts\\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000",
      );
    }
    throw new Error(
      `无法连接后端：${e instanceof Error ? e.message : String(e)}。请先启动 backend（端口 8000）`,
    );
  } finally {
    window.clearTimeout(timer);
  }
}

type SessionState = {
  sessions: SessionDTO[];
  currentSessionId: string | null;
  loading: boolean;
  error: string | null;

  fetchSessions: () => Promise<void>;
  selectSession: (id: string) => void;
  createSession: () => Promise<void>;
  renameSession: (id: string, title: string) => Promise<void>;
  deleteSession: (id: string) => Promise<void>;
  deleteSessions: (ids: string[]) => Promise<void>;
};

export const useSessionStore = create<SessionState>((set, get) => ({
  sessions: [],
  currentSessionId: null,
  loading: false,
  error: null,

  fetchSessions: async () => {
    set({ loading: true, error: null });
    try {
      const res = await fetchWithTimeout(apiUrl("/api/sessions"));
      if (!res.ok) throw new Error(`加载会话失败：HTTP ${res.status}`);
      const data = (await res.json()) as SessionDTO[];
      const sorted = [...data].sort(
        (a, b) => new Date(b.updated_at).getTime() - new Date(a.updated_at).getTime(),
      );
      set((s) => {
        let nextCurrent = s.currentSessionId;
        if (nextCurrent && !sorted.some((x) => x.id === nextCurrent)) {
          nextCurrent = sorted[0]?.id ?? null;
        }
        if (!nextCurrent && sorted.length) nextCurrent = sorted[0].id;
        return { sessions: sorted, currentSessionId: nextCurrent, loading: false };
      });
    } catch (e) {
      set({ error: String(e), loading: false });
    }
  },

  selectSession: (id) => {
    useChatStore.getState().abortStream();
    set({ currentSessionId: id });
  },

  createSession: async () => {
    set({ error: null });
    try {
      const res = await fetchWithTimeout(apiUrl("/api/sessions"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      if (!res.ok) throw new Error(`创建失败：HTTP ${res.status}`);
      const created = (await res.json()) as SessionDTO;
      await get().fetchSessions();
      set({ currentSessionId: created.id });
    } catch (e) {
      set({ error: String(e) });
    }
  },

  renameSession: async (id, title) => {
    set({ error: null });
    try {
      const res = await fetchWithTimeout(apiUrl(`/api/sessions/${id}`), {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title }),
      });
      if (!res.ok) throw new Error(`重命名失败：HTTP ${res.status}`);
      await get().fetchSessions();
    } catch (e) {
      set({ error: String(e) });
    }
  },

  deleteSession: async (id) => {
    if (get().currentSessionId === id) {
      useChatStore.getState().abortStream();
    }
    set({ error: null });
    try {
      const res = await fetchWithTimeout(apiUrl(`/api/sessions/${id}`), { method: "DELETE" });
      if (!res.ok) throw new Error(`删除失败：HTTP ${res.status}`);
      useChatStore.getState().removeSessionMessages(id);
      await get().fetchSessions();
    } catch (e) {
      set({ error: String(e) });
    }
  },

  deleteSessions: async (ids) => {
    const uniqueIds = [...new Set(ids)].filter(Boolean);
    if (uniqueIds.length === 0) return;
    const currentSessionId = get().currentSessionId;
    if (currentSessionId && uniqueIds.includes(currentSessionId)) {
      useChatStore.getState().abortStream();
    }
    set({ error: null });
    try {
      for (const id of uniqueIds) {
        const res = await fetchWithTimeout(apiUrl(`/api/sessions/${id}`), { method: "DELETE" });
        if (!res.ok) throw new Error(`删除失败：HTTP ${res.status}`);
        useChatStore.getState().removeSessionMessages(id);
      }
      await get().fetchSessions();
    } catch (e) {
      set({ error: String(e) });
    }
  },
}));
