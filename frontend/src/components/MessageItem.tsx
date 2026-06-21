import { AgentStepCard } from "@/components/AgentStepCard";
import { ICDCodeCard } from "@/components/ICDCodeCard";
import { cn } from "@/lib/utils";
import type { ChatMessage } from "@/types";

type Props = {
  message: ChatMessage;
};

export function MessageItem({ message }: Props) {
  if (message.role === "user") {
    return (
      <div className="flex justify-end">
        <div
          className={cn(
            "max-w-[min(100%,42rem)] rounded-2xl rounded-br-md bg-primary px-4 py-2.5 text-sm text-primary-foreground shadow-sm",
          )}
        >
          <p className="whitespace-pre-wrap break-words">{message.content}</p>
        </div>
      </div>
    );
  }

  const m = message;
  return (
    <div className="flex justify-start">
      <div className="max-w-[min(100%,48rem)] flex-1 space-y-2">
        {m.errorMessage ? (
          <div className="rounded-lg border border-destructive/50 bg-destructive/10 px-3 py-2 text-sm text-destructive">
            {m.errorMessage}
          </div>
        ) : null}

        <div className="rounded-2xl rounded-bl-md border bg-card px-4 py-3 text-sm shadow-sm">
          <div className="flex items-center gap-2 text-xs text-muted-foreground">
            <span
              className={cn(
                "inline-flex h-2 w-2 rounded-full",
                m.status === "streaming" && "animate-pulse bg-amber-500",
                m.status === "done" && "bg-emerald-500",
                m.status === "error" && "bg-destructive",
              )}
            />
            <span>{m.stepLabel}</span>
          </div>

          {m.tokenBuffer ? (
            <p className="mt-2 whitespace-pre-wrap break-words text-foreground leading-relaxed">{m.tokenBuffer}</p>
          ) : null}

          <AgentStepCard message={m} />

          {m.finalCodes && m.finalCodes.length > 0 ? <ICDCodeCard codes={m.finalCodes} /> : null}
        </div>
      </div>
    </div>
  );
}
