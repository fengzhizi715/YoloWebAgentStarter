// @vitest-environment jsdom

import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { api } from "./api/client";
import type { Annotation, Dataset, ImageItem } from "./types";
import type { AgentPageContext } from "./pages/AgentView";

vi.mock("./annotation/AnnotationCanvas", () => ({ AnnotationCanvas: () => null }));
vi.mock("./pages/AgentView", () => ({
  AgentView: ({ context }: { context?: AgentPageContext }) => <output data-agent-dataset>{context?.dataset?.id}</output>,
}));
vi.mock("./api/client", () => ({
  api: {
    getSystemInfo: vi.fn().mockResolvedValue({ sam: undefined }),
    listDatasets: vi.fn(),
    listClasses: vi.fn().mockResolvedValue([]),
    listImages: vi.fn(),
    getAnnotations: vi.fn(),
    replaceAnnotations: vi.fn(),
    listTrainingTasks: vi.fn().mockResolvedValue({ items: [] }),
    listTrainingDevices: vi.fn().mockResolvedValue({ items: [] }),
    listModels: vi.fn().mockResolvedValue({ items: [], total: 0 }),
    runtimeLogs: vi.fn().mockResolvedValue({ path: "", level: null, lines: [] }),
    getLlmSettings: vi.fn().mockResolvedValue({
      enabled: false, provider: "mock", api_base: "", model: "", temperature: 0.2, timeout_seconds: 30,
      api_key_configured: false, auth_scheme: "bearer", auth_header_name: "",
    }),
    getSamSettings: vi.fn().mockResolvedValue({
      enabled: false, img_size: 1024, device: "auto", model: "", fallback_mode: "box", model_configured: false,
    }),
  },
  apiUrl: (path: string) => path,
}));

const firstDataset: Dataset = {
  id: "ds-first", name: "first-set", task_type: "detect", description: null, image_count: 1,
  class_count: 0, annotated_image_count: 0, created_at: "", updated_at: "",
};
const secondDataset: Dataset = { ...firstDataset, id: "ds-second", name: "second-set", task_type: "obb" };
const image: ImageItem = {
  id: "img-first", dataset_id: firstDataset.id, file_name: "frame.png",
  split: "train", status: "unannotated", width: 64, height: 48, file_url: "/api/images/img-first/file",
  created_at: "", updated_at: "",
};
const savedAnnotation: Annotation = {
  id: "ann-first", image_id: image.id, dataset_id: firstDataset.id,
  class_id: "cls-first", class_index: 0, label: "example", color: "#22c55e",
  type: "bbox", bbox: { x: 1, y: 2, width: 12, height: 8 }, obb: null, polygon: null, source: "manual",
  created_at: "", updated_at: "",
};
const firstClass = { id: savedAnnotation.class_id, dataset_id: firstDataset.id, name: "example", color: "#22c55e", class_index: 0, created_at: "", updated_at: "" };
let root: Root;
let container: HTMLDivElement;

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

beforeEach(() => {
  vi.clearAllMocks();
  vi.mocked(api.listDatasets).mockResolvedValue([firstDataset, secondDataset]);
  vi.mocked(api.listClasses).mockResolvedValue([firstClass]);
  vi.mocked(api.listImages).mockResolvedValue({ items: [image], total: 1 });
  vi.mocked(api.getAnnotations).mockResolvedValue([]);
  window.history.replaceState(null, "", "/");
  window.sessionStorage.clear();
  // Use separate browser storage in Vitest, including on Node versions with
  // their own global localStorage.
  const savedDrafts = new Map<string, string>();
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => savedDrafts.get(key) ?? null,
    setItem: (key: string, value: string) => savedDrafts.set(key, value),
  });
  container = document.createElement("div");
  document.body.append(container);
  root = createRoot(container);
});

afterEach(() => {
  act(() => root?.unmount());
  container?.remove();
  vi.unstubAllGlobals();
});

async function renderApp() {
  await act(async () => root.render(<App />));
}

async function clickButton(label: string, selector = "button") {
  const button = Array.from(container.querySelectorAll<HTMLButtonElement>(selector))
    .find((item) => item.textContent?.trim() === label);
  if (!button) throw new Error(`Button "${label}" was not found`);
  await act(async () => button.click());
}

const openMenu = (label: string) => clickButton(label, ".starter-menu-item");
const route = () => new URLSearchParams(window.location.search);
const activeMenu = () => container.querySelector(".starter-menu-item[aria-current=page]")?.textContent;
const imageSize = () => Array.from(container.querySelectorAll<HTMLSelectElement>(".training-ws-field select"))
  .find((item) => item.labels?.[0]?.querySelector("span")?.textContent === "Image size")!;

async function setSelect(select: HTMLSelectElement, value: string) {
  await act(async () => {
    select.value = value;
    select.dispatchEvent(new Event("change", { bubbles: true }));
  });
}

async function expectHistoryMoves(move: () => void, entries: number) {
  await act(async () => {
    await new Promise<void>((resolve, reject) => {
      const onPop = () => {
        if (--entries > 0) return;
        clearTimeout(deadline);
        window.removeEventListener("popstate", onPop);
        resolve();
      };
      const deadline = window.setTimeout(() => {
        window.removeEventListener("popstate", onPop);
        reject(new Error("The browser history transition did not finish"));
      }, 1500);
      window.addEventListener("popstate", onPop);
      move();
    });
  });
}

describe("workspace navigation", () => {
  it.each(["training", "models"])("keeps a missing dataset explicit on a %s link", async (view) => {
    window.history.replaceState(null, "", `/?view=${view}&dataset=missing`);
    await renderApp();
    expect(route().get("dataset")).toBe("missing");
    expect(container.querySelector("[role=alert]")?.textContent).toContain("未找到");
    expect(api.listTrainingTasks).not.toHaveBeenCalled();
    expect(api.listModels).not.toHaveBeenCalled();
    await clickButton("返回数据集");
    expect(container.querySelector(".dataset-card")).toBeTruthy();
  });

  it("keeps the requested dataset across a menu click before the dataset list arrives", async () => {
    let finish!: (items: Dataset[]) => void;
    vi.mocked(api.listDatasets).mockReturnValueOnce(new Promise((resolve) => { finish = resolve; }));
    window.history.replaceState(null, "", "/?view=training&dataset=ds-second");
    await renderApp();
    await openMenu("模型");
    await act(async () => finish([firstDataset, secondDataset]));
    expect(route().get("dataset")).toBe(secondDataset.id);
    expect(api.listModels).toHaveBeenCalledWith(secondDataset.id, true);
  });

  it("does not substitute another photo when a bookmarked annotation image is missing", async () => {
    window.history.replaceState(null, "", "/?view=annotation&dataset=ds-first&image=missing");
    await renderApp();
    expect(route().get("image")).toBe("missing");
    expect(container.querySelector("[role=alert]")?.textContent).toContain("图片");
    expect(api.getAnnotations).not.toHaveBeenCalled();
  });

  it("restores the assistant target belonging to each history entry, including after reload", async () => {
    const ask = async (index: number) => {
      const card = container.querySelectorAll(".dataset-card")[index];
      const button = Array.from(card.querySelectorAll("button")).find((b) => b.textContent === "询问助手")!;
      await act(async () => button.click());
    };
    const assistantTarget = () => container.querySelector("[data-agent-dataset]")?.textContent;
    await renderApp();
    await ask(0);
    await openMenu("数据集");
    await ask(1);
    expect(assistantTarget()).toBe(secondDataset.id);
    await expectHistoryMoves(() => window.history.go(-2), 1);
    expect(assistantTarget()).toBe(firstDataset.id);
    act(() => root.unmount());
    root = createRoot(container);
    await renderApp();
    expect(assistantTarget()).toBe(firstDataset.id);
    await openMenu("日志");
    await openMenu("智能体");
    expect(assistantTarget()).toBe("");
  });

  it.each([true, false])("shows the saved progress when returning to the list (leave before acknowledgement=%s)", async (leaveWhileSaving) => {
    const classifyDataset = { ...firstDataset, task_type: "classify" as const, class_count: 1 };
    let finish!: () => void;
    vi.mocked(api.listDatasets).mockResolvedValue([classifyDataset]);
    vi.mocked(api.replaceAnnotations).mockImplementation(async () => {
      await new Promise<void>((resolve) => { finish = resolve; });
      vi.mocked(api.listDatasets).mockResolvedValue([{ ...classifyDataset, annotated_image_count: 1 }]);
      return [{ ...savedAnnotation, type: "classify", bbox: null }];
    });
    await renderApp();
    await clickButton("继续标注");
    await clickButton("0: example", ".class-chip");
    await clickButton("保存标注");
    if (leaveWhileSaving) {
      await clickButton("← 返回数据集");
      await clickButton("放弃修改");
      expect(container.querySelector(".dataset-progress strong")?.textContent).toBe("0%");
    }
    await act(async () => finish());
    if (!leaveWhileSaving) await clickButton("← 返回数据集");
    expect(container.querySelector(".dataset-progress strong")?.textContent).toBe("100%");
  });

  it("retains edits made while an earlier save is in flight", async () => {
    let finish!: (result: Annotation[]) => void;
    const otherAnnotation = { ...savedAnnotation, id: "ann-second" };
    vi.mocked(api.getAnnotations).mockResolvedValue([savedAnnotation, otherAnnotation]);
    vi.mocked(api.replaceAnnotations).mockReturnValueOnce(new Promise((resolve) => { finish = resolve; }));
    await renderApp();
    await clickButton("继续标注");
    const removeFirst = () => act(() => container.querySelector<HTMLButtonElement>(".annotation-delete-button")!.click());
    removeFirst();
    await clickButton("保存标注");
    removeFirst();
    await act(async () => finish([otherAnnotation]));
    expect(container.querySelectorAll(".shape-row")).toHaveLength(0);
    expect(container.querySelector(".annotation-save-state")?.textContent).toContain("未保存修改");
    await openMenu("日志");
    expect(container.querySelector("[role=alertdialog]")).toBeTruthy();
  });

  it("protects edits reverted to the original value while a different value is being saved", async () => {
    const classifyDataset = { ...firstDataset, task_type: "classify" as const };
    vi.mocked(api.listDatasets).mockResolvedValue([classifyDataset]);
    let fail!: (error: Error) => void;
    vi.mocked(api.replaceAnnotations).mockReturnValueOnce(new Promise((_resolve, reject) => { fail = reject; }));
    await renderApp();
    await clickButton("继续标注");
    await clickButton("0: example", ".class-chip");
    await clickButton("保存标注");
    await act(async () => container.querySelector<HTMLButtonElement>(".annotation-delete-button")!.click());
    await openMenu("日志");
    expect(container.querySelector("[role=alertdialog]")).toBeTruthy();
    await clickButton("继续编辑");
    await act(async () => fail(new Error("save failed")));
    expect(container.querySelector(".toast.error")?.textContent).toBe("save failed");
    await openMenu("日志");
    expect(activeMenu()).toBe("日志");
  });

  it("restores the dataset from the address and avoids annotation requests in training and models", async () => {
    window.history.replaceState(null, "", "/?view=training&dataset=ds-second");
    await renderApp();
    expect(activeMenu()).toBe("训练");
    expect(api.listTrainingTasks).toHaveBeenCalledWith(secondDataset.id);

    await openMenu("模型");
    expect(route().get("view")).toBe("models");
    expect(route().get("dataset")).toBe(secondDataset.id);
    expect(api.listModels).toHaveBeenCalledWith(secondDataset.id, true);
    expect(api.listClasses).not.toHaveBeenCalled();
    expect(api.listImages).not.toHaveBeenCalled();
  });

  it("restores old training drafts and keeps each dataset's changes separate across visits", async () => {
    window.localStorage.setItem("ywa.training.draft", JSON.stringify({
      datasetId: firstDataset.id, form: { img_size: 256 },
    }));
    await renderApp();
    await openMenu("训练");
    expect(imageSize().value).toBe("256");
    await setSelect(imageSize(), "320");
    await clickButton("保存草稿");
    const datasetSelect = container.querySelector<HTMLSelectElement>(".training-ws-field select")!;
    await setSelect(datasetSelect, secondDataset.id);
    expect(imageSize().value).toBe("640");
    await setSelect(imageSize(), "512");

    await openMenu("日志");
    await openMenu("训练");
    expect(imageSize().value).toBe("512");
    await setSelect(container.querySelector<HTMLSelectElement>(".training-ws-field select")!, firstDataset.id);
    expect(imageSize().value).toBe("320");
    await openMenu("日志");
    window.sessionStorage.clear();
    await openMenu("训练");
    expect(imageSize().value).toBe("320");
    expect(api.listImages).not.toHaveBeenCalled();
  });

  it("picks up a saved training draft from another tab when there are no outstanding local edits", async () => {
    await renderApp();
    await openMenu("训练");
    await openMenu("日志");
    const saveFromOtherTab = (img_size: number) => window.localStorage.setItem(
      `ywa.training.draft:${firstDataset.id}`, JSON.stringify({ datasetId: firstDataset.id, form: { img_size } }),
    );
    saveFromOtherTab(256);
    await openMenu("训练");
    expect(imageSize().value).toBe("256");
    await setSelect(imageSize(), "320");
    await openMenu("日志");
    saveFromOtherTab(416);
    await openMenu("训练");
    expect(imageSize().value).toBe("320");
    await clickButton("保存草稿");
    await openMenu("日志");
    saveFromOtherTab(512);
    await openMenu("训练");
    expect(imageSize().value).toBe("512");
  });

  it("restores log filters and keeps the active Settings tab on re-entry", async () => {
    await renderApp();
    await openMenu("日志");
    await setSelect(container.querySelector<HTMLSelectElement>(".logs-toolbar select")!, "100");
    await clickButton("WARNING");
    await openMenu("设置");
    await act(async () => container.querySelector<HTMLButtonElement>(".settings-section-nav-item:nth-child(2)")!.click());
    expect(route().get("view")).toBe("settings-sam");
    await openMenu("设置");
    expect(route().get("view")).toBe("settings-sam");
    await openMenu("日志");
    expect(container.querySelector<HTMLSelectElement>(".logs-toolbar select")?.value).toBe("100");
    expect(container.querySelector(".log-levels .active")?.textContent).toBe("WARNING");
    await openMenu("设置");
    expect(route().get("view")).toBe("settings-sam");
  });

  it("stays on the last chosen menu when an earlier annotation request resolves", async () => {
    let resolveAnnotations!: (annotations: Annotation[]) => void;
    vi.mocked(api.getAnnotations).mockReturnValueOnce(new Promise((resolve) => { resolveAnnotations = resolve; }));
    await renderApp();
    await clickButton("继续标注");
    expect(api.listImages).toHaveBeenCalledTimes(1);
    expect(api.getAnnotations).toHaveBeenCalledWith(firstDataset.id, image.id, expect.any(AbortSignal));
    const signal = vi.mocked(api.getAnnotations).mock.calls[0][2];
    await openMenu("日志");
    await act(async () => resolveAnnotations([]));
    expect(signal?.aborted).toBe(true);
    expect(activeMenu()).toBe("日志");
    expect(route().get("view")).toBe("logs");
    expect(container.querySelector(".annotation-layout")).toBeNull();
  });

  it("keeps unsaved annotations when Back is canceled and reuses the original entry when confirmed", async () => {
    vi.mocked(api.getAnnotations).mockResolvedValueOnce([savedAnnotation]);
    await renderApp();
    await clickButton("继续标注");
    await act(async () => container.querySelector<HTMLButtonElement>(".annotation-delete-button")!.click());
    expect(container.querySelector(".annotation-save-state")?.textContent).toContain("未保存修改");

    // The first traversal is Back. The second restores the entry for the dialog.
    await expectHistoryMoves(() => window.history.back(), 2);
    expect(route().get("image")).toBe(image.id);
    await act(async () => window.dispatchEvent(new KeyboardEvent("keydown", { key: "s", ctrlKey: true })));
    expect(api.replaceAnnotations).not.toHaveBeenCalled();
    await clickButton("继续编辑", "[role=alertdialog] button");
    expect(container.querySelector(".annotation-save-state")?.textContent).toContain("未保存修改");

    await expectHistoryMoves(() => window.history.back(), 2);
    const discard = container.querySelector<HTMLButtonElement>("[role=alertdialog] button.danger")!;
    await expectHistoryMoves(() => discard.click(), 1);
    expect(route().get("view")).toBeNull();
    expect(container.querySelector(".dataset-home-page")).toBeTruthy();
    await expectHistoryMoves(() => window.history.forward(), 1);
    expect(route().get("image")).toBe(image.id);
    expect(container.querySelector(".annotation-save-state")?.textContent).toContain("已保存");
  });
});
