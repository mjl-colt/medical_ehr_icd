import { useEffect, useState } from "react";
import { CheckSquare, MoreHorizontal, Pencil, Plus, Trash2, X } from "lucide-react";

import { Button } from "@/components/ui/button";
import {
  ContextMenu,
  ContextMenuContent,
  ContextMenuItem,
  ContextMenuSeparator,
  ContextMenuTrigger,
} from "@/components/ui/context-menu";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Input } from "@/components/ui/input";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";
import { useSessionStore } from "@/store/sessionStore";
import type { SessionDTO } from "@/types";

function formatTime(iso: string) {
  try {
    return new Date(iso).toLocaleString(undefined, { month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" });
  } catch {
    return iso;
  }
}

type RowProps = {
  session: SessionDTO;
  active: boolean;
  editing: boolean;
  selecting: boolean;
  selected: boolean;
  draftTitle: string;
  onSelect: () => void;
  onToggleSelected: () => void;
  onStartRename: () => void;
  onCommitRename: () => void;
  onCancelRename: () => void;
  onDraftChange: (v: string) => void;
  onDelete: () => void;
};

function SessionRow({
  session,
  active,
  editing,
  selecting,
  selected,
  draftTitle,
  onSelect,
  onToggleSelected,
  onStartRename,
  onCommitRename,
  onCancelRename,
  onDraftChange,
  onDelete,
}: RowProps) {
  return (
    <ContextMenu>
      <ContextMenuTrigger asChild>
        <div
          role="button"
          tabIndex={0}
          onClick={onSelect}
          onDoubleClick={(e) => {
            e.preventDefault();
            onStartRename();
          }}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              onSelect();
            }
          }}
          className={cn(
            "group flex cursor-pointer items-center gap-1 rounded-md border border-transparent px-2 py-2 text-left text-sm outline-none transition-colors hover:bg-accent/80",
            active && "border-border bg-accent",
            selected && "border-primary/40 bg-primary/10",
          )}
        >
          {selecting ? (
            <input
              type="checkbox"
              checked={selected}
              onChange={onToggleSelected}
              onClick={(e) => e.stopPropagation()}
              className="h-4 w-4 shrink-0 accent-primary"
              aria-label={`选择会话 ${session.title}`}
            />
          ) : null}
          <div className="min-w-0 flex-1">
            {editing ? (
              <Input
                autoFocus
                className="h-8 text-sm"
                value={draftTitle}
                onChange={(e) => onDraftChange(e.target.value)}
                onBlur={onCommitRename}
                onClick={(e) => e.stopPropagation()}
                onKeyDown={(e) => {
                  e.stopPropagation();
                  if (e.key === "Enter") onCommitRename();
                  if (e.key === "Escape") onCancelRename();
                }}
              />
            ) : (
              <>
                <p className="truncate font-medium leading-tight">{session.title}</p>
                <p className="truncate text-xs text-muted-foreground">{formatTime(session.updated_at)}</p>
              </>
            )}
          </div>
          {!editing && !selecting ? (
            <DropdownMenu>
              <DropdownMenuTrigger asChild onClick={(e) => e.stopPropagation()}>
                <Button variant="ghost" size="icon" className="h-8 w-8 shrink-0 opacity-0 group-hover:opacity-100">
                  <MoreHorizontal className="h-4 w-4" />
                </Button>
              </DropdownMenuTrigger>
              <DropdownMenuContent align="end" className="w-40">
                <DropdownMenuItem
                  onClick={(e) => {
                    e.stopPropagation();
                    onStartRename();
                  }}
                >
                  <Pencil className="mr-2 h-4 w-4" />
                  重命名
                </DropdownMenuItem>
                <DropdownMenuItem
                  className="text-destructive focus:text-destructive"
                  onClick={(e) => {
                    e.stopPropagation();
                    onDelete();
                  }}
                >
                  <Trash2 className="mr-2 h-4 w-4" />
                  删除
                </DropdownMenuItem>
              </DropdownMenuContent>
            </DropdownMenu>
          ) : null}
        </div>
      </ContextMenuTrigger>
      <ContextMenuContent className="w-48">
        <ContextMenuItem onClick={onStartRename}>
          <Pencil className="mr-2 h-4 w-4" />
          重命名
        </ContextMenuItem>
        <ContextMenuSeparator />
        <ContextMenuItem className="text-destructive focus:text-destructive" onClick={onDelete}>
          <Trash2 className="mr-2 h-4 w-4" />
          删除会话
        </ContextMenuItem>
      </ContextMenuContent>
    </ContextMenu>
  );
}

export function Sidebar() {
  const sessions = useSessionStore((s) => s.sessions);
  const currentSessionId = useSessionStore((s) => s.currentSessionId);
  const loading = useSessionStore((s) => s.loading);
  const error = useSessionStore((s) => s.error);
  const fetchSessions = useSessionStore((s) => s.fetchSessions);
  const selectSession = useSessionStore((s) => s.selectSession);
  const createSession = useSessionStore((s) => s.createSession);
  const renameSession = useSessionStore((s) => s.renameSession);
  const deleteSession = useSessionStore((s) => s.deleteSession);
  const deleteSessions = useSessionStore((s) => s.deleteSessions);

  const [editingId, setEditingId] = useState<string | null>(null);
  const [renameDraft, setRenameDraft] = useState("");
  const [deleteTarget, setDeleteTarget] = useState<SessionDTO | null>(null);
  const [selecting, setSelecting] = useState(false);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [confirmBatchDelete, setConfirmBatchDelete] = useState(false);

  useEffect(() => {
    void fetchSessions();
  }, [fetchSessions]);

  const startRename = (s: SessionDTO) => {
    setEditingId(s.id);
    setRenameDraft(s.title);
  };

  const commitRename = async () => {
    if (!editingId) return;
    const t = renameDraft.trim();
    if (!t) {
      setEditingId(null);
      return;
    }
    await renameSession(editingId, t);
    setEditingId(null);
  };

  const cancelRename = () => {
    setEditingId(null);
  };

  const toggleSelectMode = () => {
    setSelecting((v) => !v);
    setSelectedIds([]);
  };

  const toggleSelected = (id: string) => {
    setSelectedIds((ids) => (ids.includes(id) ? ids.filter((x) => x !== id) : [...ids, id]));
  };

  const allSelected = sessions.length > 0 && selectedIds.length === sessions.length;

  const toggleSelectAll = () => {
    setSelectedIds(allSelected ? [] : sessions.map((s) => s.id));
  };

  return (
    <aside className="flex w-[260px] shrink-0 flex-col border-r bg-card">
        <div className="border-b p-3">
          <div className="flex items-center justify-between gap-2">
            <h1 className="text-sm font-semibold">会话</h1>
            <div className="flex items-center gap-1">
              <Tooltip>
                <TooltipTrigger asChild>
                  <Button type="button" size="icon" variant="outline" className="h-8 w-8" onClick={toggleSelectMode}>
                    {selecting ? <X className="h-4 w-4" /> : <CheckSquare className="h-4 w-4" />}
                  </Button>
                </TooltipTrigger>
                <TooltipContent side="bottom">{selecting ? "退出批量选择" : "批量选择"}</TooltipContent>
              </Tooltip>
              <Tooltip>
                <TooltipTrigger asChild>
                  <Button
                    type="button"
                    size="icon"
                    variant="outline"
                    className="h-8 w-8"
                    disabled={selecting}
                    onClick={() => void createSession()}
                  >
                    <Plus className="h-4 w-4" />
                  </Button>
                </TooltipTrigger>
                <TooltipContent side="bottom">新建会话</TooltipContent>
              </Tooltip>
            </div>
          </div>
          {selecting ? (
            <div className="mt-2 flex items-center gap-2">
              <Button type="button" size="sm" variant="outline" className="h-7 flex-1 text-xs" onClick={toggleSelectAll}>
                {allSelected ? "取消全选" : "全选"}
              </Button>
              <Button
                type="button"
                size="sm"
                variant="destructive"
                className="h-7 flex-1 text-xs"
                disabled={selectedIds.length === 0}
                onClick={() => setConfirmBatchDelete(true)}
              >
                删除 {selectedIds.length}
              </Button>
            </div>
          ) : (
            <p className="mt-1 text-[11px] leading-snug text-muted-foreground">双击标题重命名 · 右键更多操作</p>
          )}
        </div>

        <ScrollArea className="min-h-0 flex-1 px-2 py-2">
          {error && !loading ? (
            <div className="space-y-2 px-2 py-3">
              <p className="text-xs text-destructive leading-relaxed">{error}</p>
              <Button type="button" size="sm" variant="outline" className="w-full" onClick={() => void fetchSessions()}>
                重试连接
              </Button>
            </div>
          ) : null}
          {loading && sessions.length === 0 && !error ? (
            <p className="px-2 py-4 text-center text-xs text-muted-foreground">加载中…</p>
          ) : null}
          {(!loading || sessions.length > 0) && !error ? (
            <div className="space-y-1">
              {sessions.map((s) => (
                <SessionRow
                  key={s.id}
                  session={s}
                  active={s.id === currentSessionId}
                  editing={editingId === s.id}
                  selecting={selecting}
                  selected={selectedIds.includes(s.id)}
                  draftTitle={renameDraft}
                  onSelect={() => (selecting ? toggleSelected(s.id) : selectSession(s.id))}
                  onToggleSelected={() => toggleSelected(s.id)}
                  onStartRename={() => startRename(s)}
                  onCommitRename={() => void commitRename()}
                  onCancelRename={cancelRename}
                  onDraftChange={setRenameDraft}
                  onDelete={() => setDeleteTarget(s)}
                />
              ))}
              {sessions.length === 0 && !loading ? (
                <p className="px-2 py-4 text-center text-xs text-muted-foreground">暂无会话，点击上方 + 新建</p>
              ) : null}
            </div>
          ) : null}
        </ScrollArea>

        <div className="border-t p-3 text-[10px] text-muted-foreground leading-relaxed">
          电子病历 ICD-10 编码辅助
          <br />
          会话与记录由后端持久化
        </div>

        <Dialog open={!!deleteTarget} onOpenChange={(o) => !o && setDeleteTarget(null)}>
          <DialogContent>
            <DialogHeader>
              <DialogTitle>删除会话？</DialogTitle>
              <DialogDescription>
                将删除会话「{deleteTarget?.title}」及其在后端保存的对话记录。
              </DialogDescription>
            </DialogHeader>
            <DialogFooter className="gap-2 sm:gap-0">
              <Button type="button" variant="outline" onClick={() => setDeleteTarget(null)}>
                取消
              </Button>
              <Button
                type="button"
                variant="destructive"
                onClick={() => {
                  if (deleteTarget) void deleteSession(deleteTarget.id);
                  setDeleteTarget(null);
                }}
              >
                删除
              </Button>
            </DialogFooter>
          </DialogContent>
        </Dialog>
        <Dialog open={confirmBatchDelete} onOpenChange={setConfirmBatchDelete}>
          <DialogContent>
            <DialogHeader>
              <DialogTitle>批量删除会话？</DialogTitle>
              <DialogDescription>
                将删除选中的 {selectedIds.length} 个会话及其在后端保存的对话记录。
              </DialogDescription>
            </DialogHeader>
            <DialogFooter className="gap-2 sm:gap-0">
              <Button type="button" variant="outline" onClick={() => setConfirmBatchDelete(false)}>
                取消
              </Button>
              <Button
                type="button"
                variant="destructive"
                disabled={selectedIds.length === 0}
                onClick={() => {
                  void deleteSessions(selectedIds);
                  setConfirmBatchDelete(false);
                  setSelecting(false);
                  setSelectedIds([]);
                }}
              >
                删除
              </Button>
            </DialogFooter>
          </DialogContent>
        </Dialog>
      </aside>
  );
}
