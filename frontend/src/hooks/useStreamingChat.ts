import { fetchEventSource } from "@microsoft/fetch-event-source";
import { useCallback } from "react";

import { apiUrl } from "@/lib/api";
import { useChatStore } from "@/store/chatStore";

export function useStreamingChat() {
  const streamCtx = useChatStore((s) => s.stream);
  const running = streamCtx !== null;

  const send = useCallback(async (sessionId: string, ehrText: string) => {
    const {
      abortStream,
      clearStream,
      appendUserMessage,
      beginAssistantMessage,
      applySse,
      finalizeAssistant,
      registerStream,
      setLastFailed,
    } = useChatStore.getState();

    abortStream();
    clearStream();
    setLastFailed(null);

    appendUserMessage(sessionId, ehrText);
    const assistantId = beginAssistantMessage(sessionId);
    const controller = new AbortController();
    registerStream({ sessionId, assistantId, controller });

    try {
      await fetchEventSource(apiUrl("/api/chat/stream"), {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "text/event-stream",
        },
        body: JSON.stringify({ session_id: sessionId, ehr_text: ehrText }),
        signal: controller.signal,
        openWhenHidden: true,
        async onopen(res) {
          if (!res.ok) {
            const text = await res.text().catch(() => "");
            throw new Error(`HTTP ${res.status} ${text}`);
          }
        },
        onmessage(ev) {
          const event = (ev.event && ev.event.trim()) || "message";
          if (event === "done") {
            finalizeAssistant(sessionId, assistantId, "done");
            return;
          }
          applySse(sessionId, assistantId, event, ev.data);
          if (event === "error") {
            finalizeAssistant(sessionId, assistantId, "error");
          }
        },
        onerror(err) {
          throw err;
        },
      });
    } catch (e) {
      const name = e instanceof Error ? e.name : "";
      if (name === "AbortError") {
        applySse(sessionId, assistantId, "error", JSON.stringify({ message: "已停止生成" }));
        finalizeAssistant(sessionId, assistantId, "error");
      } else {
        const msg = e instanceof Error ? e.message : String(e);
        setLastFailed({ sessionId, ehrText });
        applySse(sessionId, assistantId, "error", JSON.stringify({ message: msg }));
        finalizeAssistant(sessionId, assistantId, "error");
      }
    } finally {
      const s = useChatStore.getState();
      const st = s.stream;
      if (st?.assistantId === assistantId) {
        const list = s.messagesBySession[st.sessionId] ?? [];
        const m = list.find((x) => x.id === st.assistantId && x.role === "assistant");
        if (m && m.role === "assistant" && m.status === "streaming") {
          finalizeAssistant(st.sessionId, st.assistantId, "done");
        }
        clearStream();
      }
    }
  }, []);

  const stop = useCallback(() => {
    useChatStore.getState().abortStream();
  }, []);

  return { running, send, stop };
}
