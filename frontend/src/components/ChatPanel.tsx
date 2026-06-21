import { useRef, useState } from "react";
import { AlertTriangle } from "lucide-react";

import { InputBox } from "@/components/InputBox";
import { MessageList } from "@/components/MessageList";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { useStreamingChat } from "@/hooks/useStreamingChat";
import { useChatStore } from "@/store/chatStore";
import { useSessionStore } from "@/store/sessionStore";
import type { ChatMessage } from "@/types";

const DEFAULT_EHR = "患者男性，58岁，确诊2型糖尿病3年，近期多饮多尿，空腹血糖升高。";

/** 选择器内勿使用字面量 []，否则每次引用不同会触发 Zustand 无限订阅更新 */
const EMPTY_MESSAGES: ChatMessage[] = [];

type BatchJsonItem = {
  id?: string | number;
  original_diagnosis?: string;
  ehr_text: string;
};

type BatchJsonValidationResult =
  | { ok: true; items: BatchJsonItem[] }
  | { ok: false; error: string };

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function validateBatchJson(value: unknown): BatchJsonValidationResult {
  if (!Array.isArray(value)) {
    return { ok: false, error: "JSON 格式错误：顶层结构必须是数组。" };
  }
  if (value.length === 0) {
    return { ok: false, error: "JSON 格式错误：数组不能为空。" };
  }

  const items: BatchJsonItem[] = [];
  for (let index = 0; index < value.length; index += 1) {
    const row = value[index];
    const label = `第 ${index + 1} 条`;
    if (!isRecord(row)) {
      return { ok: false, error: `JSON 格式错误：${label}必须是对象。` };
    }

    const ehrText = row.ehr_text;
    if (typeof ehrText !== "string" || ehrText.trim().length === 0) {
      return { ok: false, error: `JSON 格式错误：${label}缺少有效的 ehr_text 字段。` };
    }

    const id = row.id;
    if (id != null && typeof id !== "string" && typeof id !== "number") {
      return { ok: false, error: `JSON 格式错误：${label}的 id 必须是字符串或数字。` };
    }

    const originalDiagnosis = row.original_diagnosis;
    if (originalDiagnosis != null && typeof originalDiagnosis !== "string") {
      return { ok: false, error: `JSON 格式错误：${label}的 original_diagnosis 必须是字符串。` };
    }

    items.push({
      id: id ?? undefined,
      original_diagnosis: originalDiagnosis ?? undefined,
      ehr_text: ehrText,
    });
  }

  return { ok: true, items };
}

export function ChatPanel() {
  const currentSessionId = useSessionStore((s) => s.currentSessionId);
  const sessionError = useSessionStore((s) => s.error);

  const messages = useChatStore((s) =>
    currentSessionId
      ? (s.messagesBySession[currentSessionId] ?? EMPTY_MESSAGES)
      : EMPTY_MESSAGES,
  );
  const lastFailed = useChatStore((s) => s.lastFailed);
  const setLastFailed = useChatStore((s) => s.setLastFailed);

  const { running, send, stop } = useStreamingChat();
  const [draft, setDraft] = useState(DEFAULT_EHR);
  const [batchStatus, setBatchStatus] = useState<string | null>(null);
  const [batchRunning, setBatchRunning] = useState(false);
  const stopBatchRef = useRef(false);

  const busy = running || batchRunning;
  const canSend = Boolean(currentSessionId && draft.trim().length > 0 && !busy);

  const handleSend = () => {
    if (!currentSessionId || !draft.trim() || busy) return;
    void send(currentSessionId, draft.trim());
  };

  const handleJsonFile = async (file: File) => {
    if (!currentSessionId || busy) return;

    setBatchStatus(`正在读取 ${file.name}…`);
    try {
      const text = await file.text();
      const parsed = JSON.parse(text) as unknown;
      const result = validateBatchJson(parsed);
      if (!result.ok) {
        setBatchStatus(result.error);
        return;
      }

      const { items } = result;
      stopBatchRef.current = false;
      setBatchRunning(true);
      setBatchStatus(`已读取 ${items.length} 条，开始逐条处理…`);

      for (let i = 0; i < items.length; i += 1) {
        if (stopBatchRef.current) break;

        const item = items[i];
        const id = item.id == null || item.id === "" ? `第 ${i + 1} 条` : String(item.id);
        setBatchStatus(`批量处理中：${i + 1}/${items.length}（id: ${id}）`);
        await send(currentSessionId, item.ehr_text.trim());
      }

      setBatchStatus(
        stopBatchRef.current
          ? "批量处理已停止。"
          : `批量处理完成：共 ${items.length} 条。`,
      );
    } catch (e) {
      const message = e instanceof Error ? e.message : String(e);
      setBatchStatus(`JSON 读取或解析失败：${message}`);
    } finally {
      setBatchRunning(false);
      stopBatchRef.current = false;
    }
  };

  const handleStop = () => {
    stopBatchRef.current = true;
    stop();
  };

  const handleRetry = () => {
    if (!lastFailed) return;
    setLastFailed(null);
    void send(lastFailed.sessionId, lastFailed.ehrText);
  };

  if (!currentSessionId) {
    return (
      <div className="flex flex-1 items-center justify-center p-8">
        <Card className="max-w-md">
          <CardContent className="pt-6 text-center text-sm text-muted-foreground">
            请先点击左侧「新建会话」或选择一个会话。
          </CardContent>
        </Card>
      </div>
    );
  }

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      {sessionError ? (
        <div className="shrink-0 border-b border-destructive/30 bg-destructive/10 px-4 py-2 text-xs text-destructive">
          {sessionError}
        </div>
      ) : null}

      {lastFailed ? (
        <div className="flex shrink-0 items-center justify-between gap-2 border-b border-amber-200 bg-amber-50 px-4 py-2 text-sm text-amber-900">
          <span className="flex items-center gap-2">
            <AlertTriangle className="h-4 w-4 shrink-0" />
            上次发送失败，可重试继续请求后端。
          </span>
          <div className="flex gap-2">
            <Button type="button" variant="outline" size="sm" onClick={() => setLastFailed(null)}>
              忽略
            </Button>
            <Button type="button" size="sm" onClick={handleRetry}>
              重新发送
            </Button>
          </div>
        </div>
      ) : null}

      <div className="flex min-h-0 flex-1 flex-col px-4 pt-4">
        <div className="flex min-h-0 flex-1 flex-col">
          <MessageList messages={messages} />
        </div>
      </div>

      <InputBox
        value={draft}
        onChange={setDraft}
        onSend={handleSend}
        onJsonFile={handleJsonFile}
        onStop={handleStop}
        disabled={!canSend}
        running={busy}
        batchStatus={batchStatus}
      />
    </div>
  );
}
