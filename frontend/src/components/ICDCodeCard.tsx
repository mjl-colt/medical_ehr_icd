import { Copy } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import type { FinalCode } from "@/types";

type Props = {
  codes: FinalCode[];
};

function toCsv(rows: FinalCode[]) {
  const header = "code,name,confidence,reason";
  const body = rows
    .map((r) =>
      [r.code, r.name, String(r.confidence), `"${(r.reason || "").replace(/"/g, '""')}"`].join(","),
    )
    .join("\n");
  return `${header}\n${body}`;
}

export function ICDCodeCard({ codes }: Props) {
  const copyAll = async () => {
    try {
      await navigator.clipboard.writeText(toCsv(codes));
    } catch {
      /* ignore */
    }
  };

  if (!codes.length) return null;

  return (
    <Card className="mt-3 border-emerald-200/80 bg-emerald-50/40">
      <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
        <CardTitle className="text-base">ICD-10 编码结果</CardTitle>
        <Button type="button" variant="outline" size="sm" className="gap-1" onClick={copyAll}>
          <Copy className="h-3.5 w-3.5" />
          复制全部（CSV）
        </Button>
      </CardHeader>
      <CardContent className="space-y-4">
        {codes.map((c) => (
          <div key={c.code} className="rounded-md border bg-background/80 p-3 text-sm shadow-sm">
            <div className="flex flex-wrap items-baseline gap-2">
              <span className="font-mono font-semibold text-primary">{c.code}</span>
              <span className="text-foreground">{c.name}</span>
            </div>
            <div className="mt-2 flex items-center gap-2">
              <span className="text-xs text-muted-foreground">置信度</span>
              <Progress className="h-2 flex-1" value={Math.round(Math.min(1, Math.max(0, c.confidence)) * 100)} />
              <span className="w-10 text-right text-xs tabular-nums text-muted-foreground">
                {(c.confidence * 100).toFixed(0)}%
              </span>
            </div>
            {c.reason ? <p className="mt-2 text-xs leading-relaxed text-muted-foreground">{c.reason}</p> : null}
          </div>
        ))}
      </CardContent>
    </Card>
  );
}
