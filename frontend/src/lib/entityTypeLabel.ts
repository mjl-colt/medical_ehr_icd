/** ???? ? ?????? RR / NER ?????? */
const TYPE_LABELS: Record<string, string> = {
  dis: "disease",
  sym: "symptom",
  dru: "drug",
  pro: "procedure",
  ite: "check",
  bod: "body",
  dep: "department",
  equ: "equipment",
  mic: "microbe",
  disease: "disease",
  symptom: "symptom",
  drug: "drug",
  check: "check",
};

export function entityTypeLabel(type: string | undefined, typeLabel?: string): string {
  if (typeLabel?.trim()) return typeLabel.trim();
  const key = (type || "").trim().toLowerCase();
  return TYPE_LABELS[key] ?? (key || "unknown");
}
