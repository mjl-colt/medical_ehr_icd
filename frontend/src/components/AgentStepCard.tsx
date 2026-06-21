import { useState } from "react";
import ReactMarkdown from "react-markdown";
import { ChevronDown, ChevronRight } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { entityTypeLabel } from "@/lib/entityTypeLabel";
import { cn } from "@/lib/utils";
import type { AssistantMessage, EntityItem } from "@/types";

type Tab = "entities" | "cards" | "candidates";

type Props = {
  message: AssistantMessage;
};

function dedupeEntities(items: EntityItem[]): EntityItem[] {
  const seen = new Set<string>();
  const out: EntityItem[] = [];
  for (const e of items) {
    const raw = (e.raw || "").trim();
    if (!raw) continue;
    const key = `${raw.toLowerCase()}\0${e.type || ""}`;
    if (seen.has(key)) continue;
    seen.add(key);
    out.push({ ...e, raw });
  }
  return out;
}

export function AgentStepCard({ message }: Props) {
  const [open, setOpen] = useState(false);
  const [tab, setTab] = useState<Tab>("entities");

  const displayEntities = dedupeEntities(message.entities);

  const tabs: { id: Tab; label: string; count: number }[] = [
    { id: "entities", label: "实体", count: displayEntities.length },
    { id: "cards", label: "知识卡", count: message.cards.length },
    { id: "candidates", label: "候选码", count: message.candidates.length },
  ];

  return (
    <Collapsible open={open} onOpenChange={setOpen} className="mt-2">
      <Card className="border-dashed">
        <CollapsibleTrigger asChild>
          <button
            type="button"
            className="flex w-full items-center gap-2 px-4 py-3 text-left text-sm font-medium hover:bg-muted/50"
          >
            {open ? <ChevronDown className="h-4 w-4 shrink-0" /> : <ChevronRight className="h-4 w-4 shrink-0" />}
            <span>推理过程</span>
            <span className="text-xs font-normal text-muted-foreground">
              （{displayEntities.length} 实体 · {message.cards.length} 知识卡 · {message.candidates.length} 候选）
            </span>
          </button>
        </CollapsibleTrigger>
        <CollapsibleContent>
          <CardContent className="space-y-3 border-t pt-3">
            <div className="flex flex-wrap gap-1">
              {tabs.map((t) => (
                <Button
                  key={t.id}
                  type="button"
                  size="sm"
                  variant={tab === t.id ? "default" : "ghost"}
                  className={cn("h-8", tab === t.id && "pointer-events-none")}
                  onClick={() => setTab(t.id)}
                >
                  {t.label}
                  <span className="ml-1 text-xs opacity-70">({t.count})</span>
                </Button>
              ))}
            </div>

            {tab === "entities" ? (
              <div className="flex flex-wrap gap-2">
                {displayEntities.length === 0 ? (
                  <p className="text-xs text-muted-foreground">暂无实体</p>
                ) : (
                  displayEntities.map((e, i) => (
                    <span
                      key={`${e.raw}-${e.type}-${i}`}
                      className="inline-flex items-center rounded-full bg-secondary px-2.5 py-1 text-xs text-secondary-foreground"
                    >
                      <span className="font-medium">{e.raw}</span>
                      <span className="ml-1 text-muted-foreground">
                        · {entityTypeLabel(e.type, e.type_label)}
                      </span>
                    </span>
                  ))
                )}
              </div>
            ) : null}

            {tab === "cards" ? (
              <div className="max-h-64 space-y-3 overflow-y-auto text-sm">
                {message.cards.length === 0 ? (
                  <p className="text-xs text-muted-foreground">暂无知识卡</p>
                ) : (
                  message.cards.map((c, i) => (
                    <div key={`${c.entity}-${i}`} className="rounded-md border bg-muted/30 p-3">
                      <p className="mb-2 text-xs font-semibold text-primary">{c.entity}</p>
                      <div className="max-w-none text-sm leading-relaxed text-muted-foreground [&_ul]:my-1 [&_ul]:list-disc [&_ul]:pl-4 [&_strong]:text-foreground">
                        <ReactMarkdown>{c.markdown}</ReactMarkdown>
                      </div>
                    </div>
                  ))
                )}
              </div>
            ) : null}

            {tab === "candidates" ? (
              <div className="overflow-x-auto">
                {message.candidates.length === 0 ? (
                  <p className="text-xs text-muted-foreground">暂无候选</p>
                ) : (
                  <table className="w-full text-left text-xs">
                    <thead>
                      <tr className="border-b text-muted-foreground">
                        <th className="py-1 pr-2 font-medium">实体</th>
                        <th className="py-1 pr-2 font-medium">编码</th>
                        <th className="py-1 pr-2 font-medium">名称</th>
                        <th className="py-1 font-medium">分数</th>
                      </tr>
                    </thead>
                    <tbody>
                      {message.candidates.map((row, i) => (
                        <tr key={`${row.code}-${i}`} className="border-b border-border/50">
                          <td className="py-1.5 pr-2 align-top">{row.entity}</td>
                          <td className="py-1.5 pr-2 font-mono align-top">{row.code}</td>
                          <td className="py-1.5 pr-2 align-top">{row.name}</td>
                          <td className="py-1.5 align-top tabular-nums">{row.score.toFixed(2)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>
            ) : null}

            {Object.keys(message.ranks).length > 0 ? (
              <div className="rounded-md border bg-background/50 p-2 text-xs">
                <p className="mb-1 font-medium text-muted-foreground">各阶段排序快照</p>
                {Object.entries(message.ranks).map(([stage, items]) => (
                  <div key={stage} className="mt-2">
                    <p className="font-semibold capitalize text-foreground">{stage}</p>
                    <ul className="mt-1 list-inside list-disc text-muted-foreground">
                      {items.slice(0, 5).map((it) => (
                        <li key={it.code}>
                          {it.code} {it.name}（{it.score.toFixed(2)}）
                        </li>
                      ))}
                    </ul>
                  </div>
                ))}
              </div>
            ) : null}
          </CardContent>
        </CollapsibleContent>
      </Card>
    </Collapsible>
  );
}
