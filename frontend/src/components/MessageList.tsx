import { useEffect, useRef } from "react";

import { MessageItem } from "@/components/MessageItem";
import { ScrollArea } from "@/components/ui/scroll-area";
import type { ChatMessage } from "@/types";

type Props = {
  messages: ChatMessage[];
};

export function MessageList({ messages }: Props) {
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages]);

  return (
    <ScrollArea className="h-full min-h-0 flex-1 pr-3">
      <div className="space-y-6 py-2">
        {messages.length === 0 ? (
          <p className="py-12 text-center text-sm text-muted-foreground">输入 EHR 文本开始 ICD-10 自动编码</p>
        ) : (
          messages.map((m) => <MessageItem key={m.id} message={m} />)
        )}
        <div ref={bottomRef} className="h-px w-full shrink-0" aria-hidden />
      </div>
    </ScrollArea>
  );
}
