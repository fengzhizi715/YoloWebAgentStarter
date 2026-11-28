import type { Dataset } from "../types";
import { defaultForm, type TrainingFormState } from "./helpers";

const legacyKey = "ywa.training.draft";
export const trainingDraftKey = (datasetId: string) => `${legacyKey}:${datasetId}`;

export function restoreTrainingForm(dataset: Dataset): TrainingFormState {
  const defaults = defaultForm(dataset.task_type);
  const key = trainingDraftKey(dataset.id);
  // A tab's current edits take precedence over its last explicitly saved draft.
  const sources = [
    () => window.sessionStorage.getItem(key),
    () => window.localStorage.getItem(key),
    () => window.localStorage.getItem(legacyKey),
  ];
  for (const read of sources) {
    try {
      const draft = JSON.parse(read() ?? "null") as { datasetId?: unknown; form?: unknown } | null;
      if (draft?.datasetId !== dataset.id || !draft.form || typeof draft.form !== "object" || Array.isArray(draft.form)) continue;
      const stored = draft.form as Record<string, unknown>;
      const form = { ...defaults };
      for (const field of ["epochs", "batch_size", "img_size", "workers", "seed", "val_ratio"] as const) {
        const value = stored[field];
        if (typeof value === "number" && Number.isFinite(value)) form[field] = value;
      }
      for (const field of ["name", "model", "patience", "optimizer", "lr0"] as const) {
        const value = stored[field];
        if (typeof value === "string") form[field] = value;
      }
      const { device_type, compute_mode, gpu_ids } = stored;
      if (device_type === "auto" || device_type === "cpu" || device_type === "mps" || device_type === "cuda") form.device_type = device_type;
      if (compute_mode === "single" || compute_mode === "multi") form.compute_mode = compute_mode;
      if (Array.isArray(gpu_ids)) form.gpu_ids = gpu_ids.filter((id): id is string => typeof id === "string");
      return form;
    } catch {
      // Storage may be unavailable or contain a draft from an older version.
    }
  }
  return defaults;
}
