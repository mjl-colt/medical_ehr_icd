import { ChatPanel } from "@/components/ChatPanel";
import { Sidebar } from "@/components/Sidebar";
import { TooltipProvider } from "@/components/ui/tooltip";

export default function App() {
  return (
    <TooltipProvider delayDuration={300}>
      <div className="flex h-full min-h-0 bg-background text-foreground">
        <Sidebar />
        <main className="flex min-w-0 flex-1 flex-col">
          <header className="shrink-0 border-b bg-card/50 px-6 py-3 backdrop-blur">
            <h2 className="text-lg font-semibold tracking-tight">ICD-10 自动编码助手</h2>
            <p className="text-xs text-muted-foreground">
              电子病历分析 · 候选编码与依据流式展示 · 左侧会话 / 右侧对话
            </p>
          </header>
          <div className="flex min-h-0 flex-1">
            <ChatPanel />
          </div>
        </main>
      </div>
    </TooltipProvider>
  );
}
