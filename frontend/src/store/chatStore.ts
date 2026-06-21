import { create } from "zustand";

import { reduceAssistantSse } from "@/lib/sseReducer";
import type { AssistantMessage, ChatMessage, UserMessage } from "@/types";

type StreamCtx = {
  sessionId: string;
  assistantId: string;
  controller: AbortController;
};

type LastFailed = {
  sessionId: string;
  ehrText: string;
};

type ChatState = {
  messagesBySession: Record<string, ChatMessage[]>;
  stream: StreamCtx | null;
  lastFailed: LastFailed | null;

  appendUserMessage: (sessionId: string, content: string) => void;
  beginAssistantMessage: (sessionId: string) => string;
  applySse: (sessionId: string, assistantId: string, event: string, data: string) => void;
  finalizeAssistant: (sessionId: string, assistantId: string, status: "done" | "error") => void;
  abortStream: () => void;
  registerStream: (ctx: StreamCtx) => void;
  clearStream: () => void;
  setLastFailed: (v: LastFailed | null) => void;
  removeSessionMessages: (sessionId: string) => void;
};

function updateAssistant(
  list: ChatMessage[],
  assistantId: string,
  patch: Partial<AssistantMessage>,
): ChatMessage[] {
  return list.map((m) => {
    if (m.id !== assistantId || m.role !== "assistant") return m;
    return { ...m, ...patch } as AssistantMessage;
  });
}

export const useChatStore = create<ChatState>((set, get) => ({
  messagesBySession: {},
  stream: null,
  lastFailed: null,

  appendUserMessage: (sessionId, content) => {
    const msg: UserMessage = {
      id: crypto.randomUUID(),
      role: "user",
      content,
      createdAt: Date.now(),
    };
    set((s) => ({
      messagesBySession: {
        ...s.messagesBySession,
        [sessionId]: [...(s.messagesBySession[sessionId] ?? []), msg],
      },
    }));
  },

  beginAssistantMessage: (sessionId) => {
    const id = crypto.randomUUID();
    const msg: AssistantMessage = {
      id,
      role: "assistant",
      createdAt: Date.now(),
      status: "streaming",
      stepLabel: "准备中…",
      entities: [],
      cards: [],
      candidates: [],
      ranks: {},
      tokenBuffer: "",
      finalCodes: null,
      errorMessage: null,
    };
    set((s) => ({
      messagesBySession: {
        ...s.messagesBySession,
        [sessionId]: [...(s.messagesBySession[sessionId] ?? []), msg],
      },
    }));
    return id;
  },

  applySse: (sessionId, assistantId, event, data) => {
    set((s) => {
      const list = s.messagesBySession[sessionId] ?? [];
      const target = list.find((m) => m.id === assistantId && m.role === "assistant") as
        | AssistantMessage
        | undefined;
      if (!target) return s;
      const patch = reduceAssistantSse(target, event, data);
      return {
        messagesBySession: {
          ...s.messagesBySession,
          [sessionId]: updateAssistant(list, assistantId, patch),
        },
      };
    });
  },

  finalizeAssistant: (sessionId, assistantId, status) => {
    set((s) => {
      const list = s.messagesBySession[sessionId] ?? [];
      return {
        messagesBySession: {
          ...s.messagesBySession,
          [sessionId]: updateAssistant(list, assistantId, { status }),
        },
      };
    });
  },

  abortStream: () => {
    const ctx = get().stream;
    if (ctx) {
      ctx.controller.abort();
    }
    set({ stream: null });
  },

  registerStream: (ctx) => set({ stream: ctx }),

  clearStream: () => set({ stream: null }),

  setLastFailed: (v) => set({ lastFailed: v }),

  removeSessionMessages: (sessionId) => {
    set((s) => {
      const next = { ...s.messagesBySession };
      delete next[sessionId];
      return { messagesBySession: next };
    });
  },
}));
