import { FileJson, Loader2, Send, Square } from "lucide-react";
import { useRef } from "react";

import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { cn } from "@/lib/utils";

type Props = {
  value: string;
  onChange: (v: string) => void;
  onSend: () => void;
  onJsonFile: (file: File) => void;
  onStop: () => void;
  disabled: boolean;
  running: boolean;
  batchStatus?: string | null;
};

const LONG_THRESHOLD = 3000;

export function InputBox({
  value,
  onChange,
  onSend,
  onJsonFile,
  onStop,
  disabled,
  running,
  batchStatus,
}: Props) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const len = value.length;
  const longWarn = len > LONG_THRESHOLD;

  return (
    <div className="shrink-0 space-y-2 border-t bg-background/95 p-4 backdrop-blur supports-[backdrop-filter]:bg-background/80">
      <div className="flex items-center justify-between text-xs text-muted-foreground">
        <span className={cn(longWarn && "font-medium text-amber-600")}>
          {longWarn ? `建议分段输入（当前 ${len} 字，已超过 ${LONG_THRESHOLD}）` : `${len} 字`}
        </span>
        {running ? (
          <span className="flex items-center gap-1 text-amber-600">
            <Loader2 className="h-3 w-3 animate-spin" />
            生成中…
          </span>
        ) : null}
      </div>
      {batchStatus ? (
        <div className="rounded-md border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900">
          {batchStatus}
        </div>
      ) : null}
      <Textarea
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder="粘贴或输入电子病历自由文本（主诉、现病史、诊断等）…"
        className="min-h-[100px] resize-none"
        disabled={running}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            if (!running && !disabled) onSend();
          }
        }}
      />
      <div className="flex flex-wrap items-center justify-end gap-2">
        <input
          ref={fileInputRef}
          type="file"
          accept=".json,application/json"
          className="hidden"
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) onJsonFile(file);
            e.target.value = "";
          }}
        />
        <Button
          type="button"
          variant="outline"
          size="sm"
          disabled={running}
          onClick={() => fileInputRef.current?.click()}
          className="gap-1"
        >
          <FileJson className="h-3.5 w-3.5" />
          JSON批量
        </Button>
        <Button type="button" variant="outline" size="sm" disabled={!running} onClick={onStop} className="gap-1">
          <Square className="h-3.5 w-3.5" />
          停止
        </Button>
        <Button type="button" size="sm" disabled={disabled} onClick={onSend} className="gap-1 min-w-[88px]">
          {running ? (
            <>
              <Loader2 className="h-4 w-4 animate-spin" />
              发送中
            </>
          ) : (
            <>
              <Send className="h-4 w-4" />
              发送
            </>
          )}
        </Button>
      </div>
    </div>
  );
}
