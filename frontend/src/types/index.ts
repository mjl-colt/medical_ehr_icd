export type EntityItem = {
  raw: string;
  type: string;
  type_label?: string;
  is_parent?: boolean;
  is_segment?: boolean;
  parent_raw?: string;
  rr_segments?: string[];
  normalized_result?: string;
};

export type SessionDTO = {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
};

export type RankItem = {
  code: string;
  name: string;
  score: number;
};

export type FinalCode = {
  code: string;
  name: string;
  confidence: number;
  reason: string;
};

export type UserMessage = {
  id: string;
  role: "user";
  content: string;
  createdAt: number;
};

export type AssistantMessage = {
  id: string;
  role: "assistant";
  createdAt: number;
  status: "streaming" | "done" | "error";
  stepLabel: string;
  entities: EntityItem[];
  cards: { entity: string; markdown: string }[];
  candidates: { entity: string; code: string; name: string; score: number }[];
  ranks: Record<string, RankItem[]>;
  tokenBuffer: string;
  finalCodes: FinalCode[] | null;
  errorMessage: string | null;
};

export type ChatMessage = UserMessage | AssistantMessage;
