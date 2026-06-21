import type { AssistantMessage } from "@/types";

const STEP_LABELS: Record<string, string> = {
  ner_node: "正在抽取医学实体…",
  standardize_node: "术语标准化…",
  kcr_node: "生成知识卡…",
  retrieve_node: "检索 ICD-10 候选…",
  expert_node: "术语专家排序…",
  clinician_node: "临床医生视角重排…",
  outpatient_node: "门诊医生视角重排…",
  coordinator_node: "综合协调与解释…",
};

function stepToLabel(data: { node?: string; status?: string }): string {
  const node = data.node ?? "";
  const base =
    node && STEP_LABELS[node] ? STEP_LABELS[node] : node ? `运行节点：${node}` : "处理中…";
  return data.status === "done" ? `${base.replace(/…$/, "")}（已完成）` : base;
}

export function reduceAssistantSse(
  msg: AssistantMessage,
  event: string,
  rawData: string,
): Partial<AssistantMessage> {
  let data: unknown = {};
  if (rawData && rawData.trim()) {
    try {
      data = JSON.parse(rawData);
    } catch {
      return {};
    }
  }

  switch (event) {
    case "step": {
      const d = data as { node?: string; status?: string };
      return { stepLabel: stepToLabel(d) };
    }
    case "entities": {
      const d = data as {
        items?: {
          raw?: string;
          type?: string;
          type_label?: string;
        }[];
      };
      if (!Array.isArray(d.items)) return {};
      const items = d.items
        .filter((x) => x && String(x.raw ?? "").trim())
        .map((x) => ({
          raw: String(x.raw).trim(),
          type: x.type ?? "unknown",
          type_label: x.type_label,
        }));
      return items.length > 0 ? { entities: items } : {};
    }
    case "entity": {
      const d = data as {
        raw?: string;
        type?: string;
        type_label?: string;
        is_parent?: boolean;
      };
      if (d.raw == null || d.raw === "" || d.is_parent) return {};
      return {
        entities: [
          ...msg.entities,
          {
            raw: d.raw,
            type: d.type ?? "unknown",
            type_label: d.type_label,
          },
        ],
      };
    }
    case "card": {
      const d = data as { entity?: string; markdown?: string };
      if (d.entity == null) return {};
      return {
        cards: [...msg.cards, { entity: d.entity, markdown: d.markdown ?? "" }],
      };
    }
    case "candidate": {
      const d = data as { entity?: string; code?: string; name?: string; score?: number };
      if (d.code == null) return {};
      return {
        candidates: [
          ...msg.candidates,
          {
            entity: d.entity ?? "",
            code: d.code,
            name: d.name ?? "",
            score: typeof d.score === "number" ? d.score : 0,
          },
        ],
      };
    }
    case "rank": {
      const d = data as { stage?: string; items?: { code: string; name: string; score: number }[] };
      if (!d.stage || !Array.isArray(d.items)) return {};
      return {
        ranks: { ...msg.ranks, [d.stage]: d.items },
      };
    }
    case "token": {
      const d = data as { text?: string };
      const t = d.text ?? "";
      return { tokenBuffer: msg.tokenBuffer + t };
    }
    case "final": {
      const d = data as { codes?: AssistantMessage["finalCodes"] };
      return { finalCodes: Array.isArray(d.codes) ? d.codes : null };
    }
    case "error": {
      const d = data as { message?: string };
      return {
        status: "error",
        errorMessage: d.message ?? "未知错误",
      };
    }
    case "ping":
      return {};
    default:
      return {};
  }
}
