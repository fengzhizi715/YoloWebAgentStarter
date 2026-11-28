import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type FormEvent, type ReactNode } from "react";
import { AnnotationCanvas, type AnnotationDraft } from "./annotation/AnnotationCanvas";
import { api, apiUrl } from "./api/client";
import { StarterShell, type StarterSection } from "./components/StarterShell";
import { TrainingView } from "./pages/TrainingView";
import { ModelsView } from "./pages/ModelsView";
import { SettingsView } from "./pages/SettingsView";
import { LogsView } from "./pages/LogsView";
import { AgentView, type AgentPageContext } from "./pages/AgentView";
import { AutoAnnotationModal } from "./components/AutoAnnotationModal";
import { ImportCenterModal } from "./components/ImportCenterModal";
import { readLocale, saveLocale, type AppLocale } from "./locale";
import { useWorkspaceNavigation } from "./workspaceNavigation";
import type { Annotation, BBox, ClassLabel, Dataset, DatasetQualityReport, DuplicateReport, ImageItem, SamCapabilities, SamPrediction, SplitName, TaskType, ValidationReport } from "./types";

type SettingsRoute = "settings-llm" | "settings-sam" | "settings-language";
type CardReportKind = "validation" | "quality" | "duplicates";
const ANNOTATION_IMAGE_PAGE_SIZE = 20;
const settingsTabKey = "ywa.settings.tab";

function isSettings(view: string | null): view is SettingsRoute {
  return view === "settings-llm" || view === "settings-sam" || view === "settings-language";
}

function restoreSettingsTab(): SettingsRoute {
  try {
    const saved = window.sessionStorage.getItem(settingsTabKey);
    if (isSettings(saved)) return saved;
  } catch {
    // The settings page can still open with the default tab.
  }
  return "settings-llm";
}

export default function App() {
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [loadingDatasets, setLoadingDatasets] = useState(true);
  const [datasetError, setDatasetError] = useState("");
  const [pendingActions, setPendingActions] = useState(0);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [samCapabilities, setSamCapabilities] = useState<SamCapabilities>();
  const [locale, setLocale] = useState<AppLocale>(() => readLocale());
  const [focusTrainingTaskId, setFocusTrainingTaskId] = useState<string>();
  const [focusModelId, setFocusModelId] = useState<string>();
  const datasetRequest = useRef(0);
  const latestAction = useRef(0);
  const clearFeedback = useCallback(() => { setError(""); setNotice(""); }, []);
  const { route, current, navigate, setAnnotationDirty, dialog: leaveDialog } = useWorkspaceNavigation(clearFeedback);
  const { view, datasetId } = route;
  const [lastSettings, setLastSettings] = useState(() => isSettings(view) ? view : restoreSettingsTab());
  const selected = datasets.find((dataset) => dataset.id === datasetId);
  const canUseFirstDataset = view === "training" || view === "models";
  const displayedDataset = !datasetId && canUseFirstDataset ? datasets[0] : selected;
  const atDatasetHome = view === "workspace";
  const wasAtDatasetHome = useRef(atDatasetHome);
  const activeSection: StarterSection = view === "annotation" ? "workspace" : isSettings(view) ? "settings" : view;

  const refreshDatasets = useCallback(async (signal?: AbortSignal) => {
    const request = ++datasetRequest.current;
    try {
      const items = await api.listDatasets(signal);
      if (!signal?.aborted && request === datasetRequest.current) {
        setDatasets(items);
        setDatasetError("");
      }
      return items;
    } catch (reason) {
      if (!signal?.aborted && request === datasetRequest.current) setDatasetError(errorMessage(reason));
      throw reason;
    } finally {
      if (!signal?.aborted && request === datasetRequest.current) setLoadingDatasets(false);
    }
  }, []);

  useEffect(() => { saveLocale(locale); }, [locale]);

  useEffect(() => {
    const controller = new AbortController();
    void refreshDatasets(controller.signal).catch(() => undefined);
    api.getSystemInfo().then((info) => {
      if (!controller.signal.aborted) setSamCapabilities(info.sam);
    }).catch((reason: unknown) => {
      if (!controller.signal.aborted) setError(errorMessage(reason));
    });
    return () => controller.abort();
  }, [refreshDatasets]);

  useEffect(() => {
    const returningHome = atDatasetHome && !wasAtDatasetHome.current;
    wasAtDatasetHome.current = atDatasetHome;
    if (returningHome) void refreshDatasets().catch(() => undefined);
  }, [atDatasetHome, refreshDatasets]);

  useEffect(() => {
    if (!isSettings(view)) return;
    setLastSettings(view);
    try {
      window.sessionStorage.setItem(settingsTabKey, view);
    } catch {
      // The current app instance still retains the active tab.
    }
  }, [view]);

  useEffect(() => {
    if (canUseFirstDataset && !datasetId && displayedDataset && current.current === route) {
      navigate({ ...route, datasetId: displayedDataset.id }, true);
    }
  }, [canUseFirstDataset, current, datasetId, displayedDataset, navigate, route]);

  const run = async <T,>(action: (isCurrent: () => boolean) => Promise<T>): Promise<T | undefined> => {
    if (route !== current.current) return;
    const request = ++latestAction.current;
    const isCurrent = () => route === current.current && request === latestAction.current;
    setPendingActions((count) => count + 1);
    clearFeedback();
    try {
      const result = await action(isCurrent);
      return isCurrent() ? result : undefined;
    } catch (reason) {
      if (isCurrent()) setError(errorMessage(reason));
      return undefined;
    } finally {
      setPendingActions((count) => count - 1);
    }
  };

  const navigateMenu = (section: StarterSection) => {
    if (section === view || (section === "settings" && isSettings(view))) return;
    const keepDatasetId = section === "workspace" && !loadingDatasets && !datasetError ? selected?.id : datasetId;
    navigate({
      view: section === "settings" ? lastSettings : section,
      datasetId: keepDatasetId ?? (section === "training" || section === "models" ? datasets[0]?.id : undefined),
    });
  };

  const resolveDataset = async (id: string) => {
    return datasets.find((item) => item.id === id) ?? (await refreshDatasets()).find((item) => item.id === id);
  };

  const openAgentDataset = (id: string) => void run(async (isCurrent) => {
    const dataset = await resolveDataset(id);
    if (!isCurrent()) return;
    if (!dataset) throw new Error(`未找到数据集 ${id}`);
    navigate({ view: "workspace", datasetId: dataset.id });
  });

  const openAgentTrainingTask = (id: string | undefined, taskId: string) => void run(async (isCurrent) => {
    const targetId = id ?? (await api.listTrainingTasks()).items.find((item) => item.id === taskId)?.dataset_id;
    if (!isCurrent()) return;
    if (!targetId) throw new Error(`未找到训练任务 ${taskId} 所属数据集`);
    const dataset = await resolveDataset(targetId);
    if (!isCurrent()) return;
    if (!dataset) throw new Error(`未找到数据集 ${targetId}`);
    setFocusTrainingTaskId(taskId);
    navigate({ view: "training", datasetId: dataset.id });
  });

  const openAgentModel = (id: string | undefined, modelId: string) => void run(async (isCurrent) => {
    const targetId = id ?? (await api.listModels(undefined, true)).items.find((item) => item.id === modelId)?.dataset_id;
    if (!isCurrent()) return;
    if (!targetId) throw new Error(`未找到模型 ${modelId} 所属数据集`);
    const dataset = await resolveDataset(targetId);
    if (!isCurrent()) return;
    if (!dataset) throw new Error(`未找到数据集 ${targetId}`);
    setFocusModelId(modelId);
    navigate({ view: "models", datasetId: dataset.id });
  });

  const openAgent = (focus: AgentPageContext) => {
    navigate({ view: "agent", datasetId: focus.dataset?.id ?? displayedDataset?.id, agentContext: focus });
  };

  const datasetPage = canUseFirstDataset || view === "annotation";
  const missingDataset = !loadingDatasets && Boolean(datasetId) && !selected;
  const waitingForList = atDatasetHome && !datasets.length && (loadingDatasets || Boolean(datasetError));
  return (
    <StarterShell active={activeSection} datasetName={displayedDataset?.name} onNavigate={navigateMenu} locale={locale}>
      {(error || (atDatasetHome && datasets.length > 0 && datasetError)) && <div className="toast error">{error || datasetError}</div>}
      {notice && <div className="toast success">{notice}</div>}
      {leaveDialog}
      {(datasetPage && !displayedDataset) || waitingForList ? (
        <main className="dataset-home-page">
          <div className="dataset-empty" role={datasetError || missingDataset ? "alert" : "status"}>
            {datasetError || (loadingDatasets ? "正在加载数据集…" : missingDataset ? "未找到链接指定的数据集。" : "请先创建或选择一个数据集。")}
          </div>
          {datasetError && <button type="button" className="button" onClick={() => void refreshDatasets().catch(() => undefined)}>重新加载数据集</button>}
          {!loadingDatasets && !atDatasetHome && <button type="button" className="button" onClick={() => navigate({ view: "workspace" })}>返回数据集</button>}
        </main>
      ) : view === "annotation" && displayedDataset ? (
        <AnnotationWorkspace
          key={displayedDataset.id}
          dataset={displayedDataset}
          imageId={route.imageId}
          onImageChange={(imageId) => {
            if (current.current === route) navigate({ ...route, imageId }, true);
          }}
          onBack={() => navigate({ view: "workspace", datasetId })}
          onDirtyChange={setAnnotationDirty}
          leavePending={Boolean(leaveDialog)}
          onProgressChanged={() => {
            if (current.current.view === "workspace") void refreshDatasets().catch(() => undefined);
          }}
          onClassCreated={() => void refreshDatasets().catch(() => undefined)}
          samCapabilities={samCapabilities}
        />
      ) : view === "training" && displayedDataset ? (
        <TrainingView
          datasets={datasets}
          dataset={displayedDataset}
          onDatasetChange={(dataset) => navigate({ view, datasetId: dataset.id })}
          onOpenModels={() => navigate({ view: "models", datasetId: displayedDataset.id })}
          onAskAgent={(task) => openAgent({
            dataset: { id: task.dataset_id, name: datasets.find((d) => d.id === task.dataset_id)?.name ?? task.dataset_id },
            trainingTask: { id: task.id, name: task.name },
          })}
          focusTaskId={focusTrainingTaskId}
          onFocusTaskConsumed={() => setFocusTrainingTaskId(undefined)}
        />
      ) : view === "models" && displayedDataset ? (
        <ModelsView
          key={displayedDataset.id}
          dataset={displayedDataset}
          focusModelId={focusModelId}
          onFocusModelConsumed={() => setFocusModelId(undefined)}
          onAskAgent={(model) => openAgent({
            dataset: model.dataset_id ? { id: model.dataset_id, name: datasets.find((d) => d.id === model.dataset_id)?.name ?? model.dataset_id } : undefined,
            model: { id: model.id, name: model.name },
          })}
        />
      ) : isSettings(view) ? (
        <SettingsView
          tab={view === "settings-llm" ? "llm" : view === "settings-sam" ? "sam" : "language"}
          locale={locale}
          onLocaleChange={setLocale}
          onTabChange={(tab) => navigate({ view: `settings-${tab}`, datasetId })}
          onSamSettingsChange={() => {
            api.getSystemInfo().then((info) => setSamCapabilities(info.sam)).catch(() => undefined);
          }}
        />
      ) : view === "logs" ? (
        <LogsView locale={locale} />
      ) : view === "agent" ? (
        <AgentView
          locale={locale}
          context={route.agentContext}
          onOpenDataset={openAgentDataset}
          onOpenTrainingTask={openAgentTrainingTask}
          onOpenModel={openAgentModel}
        />
      ) : (
        <DatasetHome
          datasets={datasets}
          busy={pendingActions > 0}
          onCreate={(name, taskType) => void run(async (isCurrent) => {
            const dataset = await api.createDataset(name, taskType);
            await refreshDatasets();
            if (!isCurrent()) return;
            navigate({ view: "workspace", datasetId: dataset.id }, true);
            setNotice("数据集已创建");
          })}
          onImport={(file, name, taskType, format) => void run(async (isCurrent) => {
            const result = format === "coco" ? await api.importCoco(file, name, taskType) : await api.importYolo(file, name, taskType);
            await refreshDatasets();
            if (!isCurrent()) return;
            navigate({ view: "workspace", datasetId: result.dataset.id }, true);
            setNotice(`已导入 ${result.imported_images} 张图片和 ${result.imported_annotations} 个标注`);
          })}
          onValidate={(dataset) => run(() => api.validateDataset(dataset.id))}
          onQuality={(dataset) => run(() => api.qualityReport(dataset.id))}
          onAskAgent={(dataset) => openAgent({ dataset: { id: dataset.id, name: dataset.name } })}
          agentLabel={locale === "zh" ? "询问助手" : "Ask assistant"}
          onAutoAnnotationComplete={() => void run(() => refreshDatasets())}
          onVideoImportComplete={async (task) => {
            await run(async (isCurrent) => {
              const items = await refreshDatasets();
              if (!isCurrent()) return;
              const dataset = items.find((item) => item.id === task.dataset_id);
              if (dataset) navigate({ view: "workspace", datasetId: dataset.id }, true);
              setNotice(`已从视频导入 ${task.generated_images} 张图片`);
            });
          }}
          onContinueAnnotation={(dataset) => navigate({ view: "annotation", datasetId: dataset.id })}
          onUpload={(dataset, files, split) => void run(async (isCurrent) => {
            const result = await api.uploadImages(dataset.id, files, split);
            await refreshDatasets();
            if (isCurrent()) setNotice(`已添加 ${result.imported} 张图片到 ${split}`);
          })}
          onTrain={(dataset) => navigate({ view: "training", datasetId: dataset.id })}
          onDuplicates={(dataset) => run(() => api.duplicateReport(dataset.id))}
          onDelete={(dataset) => void run(async (isCurrent) => {
            await api.deleteDataset(dataset.id);
            ++datasetRequest.current;
            setDatasets((items) => items.filter((item) => item.id !== dataset.id));
            if (!isCurrent()) return;
            if (datasetId === dataset.id) navigate({ view: "workspace" }, true);
            setNotice(`数据集“${dataset.name}”已删除`);
          })}
        />
      )}
    </StarterShell>
  );
}

function AnnotationWorkspace({ dataset, imageId, onImageChange, onBack, onDirtyChange, onClassCreated, onProgressChanged, leavePending, samCapabilities }: {
  dataset: Dataset;
  imageId?: string;
  onImageChange: (imageId: string) => void;
  onBack: () => void;
  onDirtyChange: (dirty: boolean) => void;
  onClassCreated: () => void;
  onProgressChanged: () => void;
  leavePending: boolean;
  samCapabilities?: SamCapabilities;
}) {
  const [catalog, setCatalog] = useState<{ classes: ClassLabel[]; images: ImageItem[] }>();
  const [loaded, setLoaded] = useState<{ imageId: string; annotations: Annotation[] }>();
  const [activeClassId, setActiveClassId] = useState("");
  const [imageSplitFilter, setImageSplitFilter] = useState<SplitName | "">("");
  const [busy, setBusy] = useState(false);
  const [loadError, setLoadError] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const images = catalog?.images ?? [];
  const index = imageId
    ? images.findIndex((item) => item.id === imageId)
    : Math.max(0, images.findIndex((item) => item.status === "unannotated"));
  const image = images[index];
  const targetId = image?.id;
  const missingImage = Boolean(catalog && imageId && !image);

  useEffect(() => {
    const controller = new AbortController();
    const signal = controller.signal;
    void Promise.all([api.listClasses(dataset.id, signal), api.listImages(dataset.id, signal)])
      .then(([classes, page]) => {
        if (signal.aborted) return;
        setCatalog({ classes, images: page.items });
        setActiveClassId(classes[0]?.id ?? "");
      })
      .catch((reason: unknown) => { if (!signal.aborted) setLoadError(errorMessage(reason)); });
    return () => controller.abort();
  }, [dataset.id]);

  useEffect(() => {
    if (targetId && !imageId) onImageChange(targetId);
  }, [targetId, imageId, onImageChange]);

  useEffect(() => {
    if (!targetId) return;
    const controller = new AbortController();
    const signal = controller.signal;
    setLoadError("");
    setError("");
    setNotice("");
    api.getAnnotations(dataset.id, targetId, signal).then((annotations) => {
      if (!signal.aborted) setLoaded({ imageId: targetId, annotations });
    }).catch((reason: unknown) => { if (!signal.aborted) setLoadError(errorMessage(reason)); });
    return () => controller.abort();
  }, [dataset.id, targetId]);

  if (!catalog || !image || !loaded || loaded.imageId !== image.id) {
    const emptyMessage = missingImage ? "未在此数据集中找到链接指定的图片。" : "该数据集还没有图片可标注。";
    return <main className="dataset-home-page">
      <button type="button" className="button" onClick={onBack}>← 返回数据集</button>
      <div className="dataset-empty" role={loadError || missingImage ? "alert" : "status"}>
        {loadError || (catalog && !image ? emptyMessage : "正在加载标注…")}
      </div>
    </main>;
  }

  const selectImage = (item: ImageItem | undefined) => {
    if (item && !busy && !leavePending) onImageChange(item.id);
  };
  const run = async <T,>(action: () => Promise<T>): Promise<T> => {
    setBusy(true);
    setError("");
    setNotice("");
    try {
      return await action();
    } catch (reason) {
      setError(errorMessage(reason));
      throw reason;
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      {error && <div className="toast error">{error}</div>}
      {notice && <div className="toast success">{notice}</div>}
      <AnnotationView
        key={image.id}
        dataset={dataset}
        image={image}
        images={catalog.images}
        imageSplitFilter={imageSplitFilter}
        onImageSplitFilterChange={setImageSplitFilter}
        onImageSelect={selectImage}
        classes={catalog.classes}
        annotations={loaded.annotations}
        activeClassId={activeClassId}
        onClassChange={setActiveClassId}
        onBack={onBack}
        onPrevious={() => selectImage(catalog.images[index - 1])}
        onNext={() => selectImage(catalog.images[index + 1])}
        hasPrevious={index > 0}
        hasNext={index >= 0 && index < catalog.images.length - 1}
        onDirtyChange={onDirtyChange}
        onSave={(drafts) => run(async () => {
          const saved = await api.replaceAnnotations(dataset.id, image.id, drafts.map(stripDraftId));
          setLoaded((current) => current?.imageId === image.id ? { imageId: image.id, annotations: saved } : current);
          setCatalog((current) => current && {
            ...current,
            images: current.images.map((item) =>
              item.id === image.id ? { ...item, status: saved.length ? "annotated" : "unannotated" } : item
            ),
          });
          if (Boolean(loaded.annotations.length) !== Boolean(saved.length)) onProgressChanged();
          setNotice("本次提交的标注已保存");
        })}
        onCreateClass={(name, color) => run(async () => {
          const created = await api.createClass(dataset.id, name, color);
          setCatalog((current) => current && {
            ...current,
            classes: [...current.classes, created].sort((left, right) => left.class_index - right.class_index),
          });
          setActiveClassId(created.id);
          onClassCreated();
          setNotice(`已新增类别“${created.name}”`);
          return created;
        })}
        onSam={(box) => run(() => api.samPredict({ image_id: image.id, class_id: activeClassId, prompt_type: "box", box }))}
        onSamPoints={(points) => run(() => api.samPredict({
          image_id: image.id,
          class_id: activeClassId,
          prompt_type: "point",
          points: points.map(([x, y]) => ({ x, y, label: 1 })),
        }))}
        busy={busy || leavePending}
        samCapabilities={samCapabilities}
      />
    </>
  );
}

export function DatasetHome(props: {
  datasets: Dataset[];
  busy: boolean;
  onCreate: (name: string, type: TaskType) => void;
  onImport: (file: File, name: string, type: TaskType, format: "yolo" | "coco") => void;
  onValidate: (dataset: Dataset) => Promise<ValidationReport | undefined>;
  onQuality: (dataset: Dataset) => Promise<DatasetQualityReport | undefined>;
  onAskAgent?: (dataset: Dataset) => void;
  agentLabel?: string;
  onAutoAnnotationComplete?: () => void;
  onVideoImportComplete?: (task: import("./types").VideoImportTask) => Promise<void> | void;
  onContinueAnnotation: (dataset: Dataset) => void;
  onUpload: (dataset: Dataset, files: File[], split: SplitName) => void;
  onTrain: (dataset: Dataset) => void;
  onDuplicates: (dataset: Dataset) => Promise<DuplicateReport | undefined>;
  onDelete: (dataset: Dataset) => void;
}) {
  const [dialog, setDialog] = useState<"create" | "import" | null>(null);
  const [exportTarget, setExportTarget] = useState<Dataset>();
  const [exportFormat, setExportFormat] = useState<"yolo" | "coco">("yolo");
  const [deleteTarget, setDeleteTarget] = useState<Dataset>();
  const [uploadTarget, setUploadTarget] = useState<Dataset>();
  const [uploadFiles, setUploadFiles] = useState<File[]>([]);
  const [uploadSplit, setUploadSplit] = useState<SplitName>("train");
  const [name, setName] = useState("");
  const [taskType, setTaskType] = useState<TaskType>("detect");
  const [validationReports, setValidationReports] = useState<Record<string, ValidationReport>>({});
  const [qualityReports, setQualityReports] = useState<Record<string, DatasetQualityReport>>({});
  const [duplicateReports, setDuplicateReports] = useState<Record<string, DuplicateReport>>({});
  const [expandedReports, setExpandedReports] = useState<Record<string, CardReportKind | undefined>>({});
  const uploadFileRef = useRef<HTMLInputElement>(null);
  const [draggingImages, setDraggingImages] = useState(false);
  const [autoAnnotationTarget, setAutoAnnotationTarget] = useState<Dataset>();

  const closeDialog = () => {
    setDialog(null);
    setName("");
    setTaskType("detect");
  };
  const create = () => {
    if (!name.trim()) return;
    props.onCreate(name.trim(), taskType);
    closeDialog();
  };
  const closeUpload = () => {
    setUploadTarget(undefined);
    setUploadFiles([]);
    setUploadSplit("train");
    setDraggingImages(false);
  };
  const chooseImages = (files?: FileList | File[]) => {
    if (files) setUploadFiles(Array.from(files));
  };
  const startUpload = () => {
    if (!uploadTarget || !uploadFiles.length) return;
    props.onUpload(uploadTarget, uploadFiles, uploadSplit);
    closeUpload();
  };
  const openExport = (dataset: Dataset) => {
    setExportTarget(dataset);
    setExportFormat("yolo");
  };
  const exportUrl = exportTarget && (exportFormat === "coco" ? api.exportCocoUrl(exportTarget.id) : api.exportYoloUrl(exportTarget.id));
  const isReportOpen = (datasetId: string, kind: CardReportKind) => expandedReports[datasetId] === kind;
  const closeReport = (datasetId: string) => setExpandedReports((items) => ({ ...items, [datasetId]: undefined }));
  const openReport = (datasetId: string, kind: CardReportKind) => setExpandedReports((items) => ({ ...items, [datasetId]: kind }));
  const toggleValidation = async (dataset: Dataset) => {
    if (isReportOpen(dataset.id, "validation")) return closeReport(dataset.id);
    if (validationReports[dataset.id]) return openReport(dataset.id, "validation");
    const report = await props.onValidate(dataset);
    if (report) { setValidationReports((items) => ({ ...items, [dataset.id]: report })); openReport(dataset.id, "validation"); }
  };
  const toggleQuality = async (dataset: Dataset) => {
    if (isReportOpen(dataset.id, "quality")) return closeReport(dataset.id);
    if (qualityReports[dataset.id]) return openReport(dataset.id, "quality");
    const report = await props.onQuality(dataset);
    if (report) { setQualityReports((items) => ({ ...items, [dataset.id]: report })); openReport(dataset.id, "quality"); }
  };
  const toggleDuplicates = async (dataset: Dataset) => {
    if (isReportOpen(dataset.id, "duplicates")) return closeReport(dataset.id);
    if (duplicateReports[dataset.id]) return openReport(dataset.id, "duplicates");
    const report = await props.onDuplicates(dataset);
    if (report) { setDuplicateReports((items) => ({ ...items, [dataset.id]: report })); openReport(dataset.id, "duplicates"); }
  };

  return <main className="dataset-home-page">
    <header className="dataset-home-header">
      <div><h1>数据集</h1><p>在这里创建、导入和管理你的 YOLO 数据集。</p></div>
      <div className="header-actions"><button className="button" onClick={() => setDialog("import")}>导入数据集</button><button className="button primary" onClick={() => setDialog("create")}>新建数据集</button></div>
    </header>
    <section className="dataset-overview">
      <div className="section-title-row"><div><span className="eyebrow">ALL DATASETS</span><h2>所有数据集</h2></div><span className="dataset-total">{props.datasets.length} 个数据集</span></div>
      <div className="dataset-grid">
        {props.datasets.map((dataset, index) => <article key={dataset.id} className="dataset-card">
          <header><span className={`dataset-icon tone-${index % 3}`}>{dataset.task_type === "segment" || dataset.task_type === "obb" ? "◇" : dataset.task_type === "classify" ? "○" : "□"}</span><div><h2>{dataset.name}</h2><small>{taskDescription(dataset.task_type)}</small></div><div className="dataset-card-header-actions"><span className="status ready">就绪</span><button className="dataset-add-image-action" disabled={props.busy} onClick={() => setUploadTarget(dataset)}>+ 添加图片</button></div></header>
          <div className="dataset-metrics"><span><small>图片</small><strong>{dataset.image_count.toLocaleString()}</strong></span><span><small>类别</small><strong>{dataset.class_count.toLocaleString()}</strong></span></div>
          <div className="dataset-progress"><span>标注进度</span><strong>{dataset.image_count ? `${Math.round(dataset.annotated_image_count / dataset.image_count * 100)}%` : "等待导入"}</strong></div>
          <div className="progress-track"><i style={{ width: `${dataset.image_count ? dataset.annotated_image_count / dataset.image_count * 100 : 0}%` }} /></div>
          <button className="button primary dataset-primary-action" disabled={props.busy || !dataset.image_count} onClick={() => props.onContinueAnnotation(dataset)}>继续标注</button>
          <div className="dataset-card-actions">
            {props.onAskAgent ? <button className="button" disabled={props.busy} onClick={() => props.onAskAgent?.(dataset)}>{props.agentLabel ?? "询问助手"}</button> : null}
            <button className="button" disabled={props.busy} onClick={() => props.onTrain(dataset)}>训练</button>
            <button className="button dataset-auto-annotation-action" disabled={props.busy || !dataset.image_count} onClick={() => setAutoAnnotationTarget(dataset)}>自动标注</button>
            <button className="button" disabled={props.busy || !dataset.image_count} onClick={() => openExport(dataset)}>导出数据集</button>
            <button className="button" disabled={props.busy || !dataset.image_count} onClick={() => void toggleDuplicates(dataset)}>{isReportOpen(dataset.id, "duplicates") ? "收起重复图" : "重复/相似图"}</button>
            <button className="button" disabled={props.busy} onClick={() => void toggleValidation(dataset)}>{isReportOpen(dataset.id, "validation") ? "收起校验" : "运行校验"}</button>
            <button className="button" disabled={props.busy} onClick={() => void toggleQuality(dataset)}>{isReportOpen(dataset.id, "quality") ? "收起报告" : "质量报告"}</button>
            <button className="button dataset-delete-action" disabled={props.busy} onClick={() => setDeleteTarget(dataset)}>删除</button>
          </div>
          {isReportOpen(dataset.id, "validation") && validationReports[dataset.id] && <CardReport onClose={() => closeReport(dataset.id)}><ValidationPanel report={validationReports[dataset.id]} compact /></CardReport>}
          {isReportOpen(dataset.id, "quality") && qualityReports[dataset.id] && <CardReport onClose={() => closeReport(dataset.id)}><QualityPanel report={qualityReports[dataset.id]} compact /></CardReport>}
          {isReportOpen(dataset.id, "duplicates") && duplicateReports[dataset.id] && <CardReport onClose={() => closeReport(dataset.id)}><DuplicatePanel report={duplicateReports[dataset.id]} compact /></CardReport>}
        </article>)}
        {!props.datasets.length && <section className="dataset-empty-card"><span className="dataset-empty-icon">□</span><h2>还没有数据集</h2><p>新建一个空数据集，或导入已有的 YOLO ZIP 数据集。</p><div><button className="button" onClick={() => setDialog("import")}>导入数据</button><button className="button primary" onClick={() => setDialog("create")}>新建数据集</button></div></section>}
      </div>
    </section>
    {autoAnnotationTarget && <AutoAnnotationModal dataset={autoAnnotationTarget} onClose={() => setAutoAnnotationTarget(undefined)} onChanged={() => props.onAutoAnnotationComplete?.()} />}
    {dialog === "import" && <ImportCenterModal busy={props.busy} onClose={closeDialog} onArchiveImport={props.onImport} onVideoCompleted={(task) => props.onVideoImportComplete?.(task)} />}
    {dialog === "create" && <div className="modal-backdrop data-exchange-backdrop" role="presentation" onMouseDown={closeDialog}>
      <section className="dataset-dialog data-exchange-dialog" role="dialog" aria-modal="true" aria-labelledby="dataset-dialog-title" onMouseDown={(event) => event.stopPropagation()}>
        <header className="data-exchange-header"><div><span className="eyebrow">NEW DATASET</span><h2 id="dataset-dialog-title">新建数据集</h2><p>创建后即可上传图片并开始标注。</p></div><button className="icon-button" onClick={closeDialog} aria-label="关闭">×</button></header>
        <div className="exchange-fields"><label>数据集名称<input value={name} placeholder="例如：my-dataset" onChange={(event) => setName(event.target.value)} autoFocus /></label><label>任务类型<select value={taskType} onChange={(event) => setTaskType(event.target.value as TaskType)}><option value="detect">目标检测（Bounding Box）</option><option value="segment">实例分割（Polygon / SAM）</option><option value="obb">旋转框（OBB）</option><option value="classify">图像分类</option></select></label></div>
        <footer className="data-exchange-footer"><span>创建后可从卡片继续导入图片或已有数据集。</span><div><button className="button" onClick={closeDialog}>取消</button><button className="button primary" disabled={props.busy || !name.trim()} onClick={create}>创建数据集</button></div></footer>
      </section>
    </div>}
    {uploadTarget && <div className="modal-backdrop data-exchange-backdrop" role="presentation" onMouseDown={closeUpload}>
      <section className="dataset-dialog data-exchange-dialog" role="dialog" aria-modal="true" aria-labelledby="dataset-upload-dialog-title" onMouseDown={(event) => event.stopPropagation()}>
        <header className="data-exchange-header"><div><span className="eyebrow">ADD IMAGES</span><h2 id="dataset-upload-dialog-title">添加图片到“{uploadTarget.name}”</h2><p>选择多张图片并指定 split，图片会进入当前本地数据集。</p></div><button className="icon-button" onClick={closeUpload} aria-label="关闭">×</button></header>
        <div className="upload-options"><label>导入到 split<select value={uploadSplit} onChange={(event) => setUploadSplit(event.target.value as SplitName)}><option value="train">train · 训练集</option><option value="val">val · 验证集</option><option value="test">test · 测试集</option></select></label></div>
        <input ref={uploadFileRef} type="file" accept="image/*" multiple hidden onChange={(event) => { chooseImages(event.target.files ?? undefined); event.currentTarget.value = ""; }} />
        <button className={draggingImages ? "exchange-dropzone dragging" : "exchange-dropzone"} onClick={() => uploadFileRef.current?.click()} onDragEnter={(event) => { event.preventDefault(); setDraggingImages(true); }} onDragOver={(event) => event.preventDefault()} onDragLeave={() => setDraggingImages(false)} onDrop={(event) => { event.preventDefault(); setDraggingImages(false); chooseImages(event.dataTransfer.files); }}><span className="exchange-dropzone-icon">⇧</span><strong>{uploadFiles.length ? `已选择 ${uploadFiles.length} 张图片` : "拖放或选择图片"}</strong><small>{uploadFiles.length ? uploadFiles.slice(0, 3).map((file) => file.name).join("、") + (uploadFiles.length > 3 ? ` 等 ${uploadFiles.length} 张` : "") : "支持 JPG、PNG、WEBP 等常见图片格式，可多选"}</small></button>
        <footer className="data-exchange-footer"><span>原图会复制到受管数据目录，现有标注不会受影响。</span><div><button className="button" onClick={closeUpload}>取消</button><button className="button primary" disabled={props.busy || !uploadFiles.length} onClick={startUpload}>添加 {uploadFiles.length || ""} 张图片</button></div></footer>
      </section>
    </div>}
    {exportTarget && <div className="modal-backdrop data-exchange-backdrop" role="presentation" onMouseDown={() => setExportTarget(undefined)}>
      <section className="dataset-dialog data-exchange-dialog" role="dialog" aria-modal="true" aria-labelledby="dataset-export-dialog-title" onMouseDown={(event) => event.stopPropagation()}>
        <header className="data-exchange-header"><div><span className="eyebrow">EXPORT CENTER</span><h2 id="dataset-export-dialog-title">导出“{exportTarget.name}”</h2><p>导出会使用当前已保存的图片 split、类别和标注。</p></div><button className="icon-button" onClick={() => setExportTarget(undefined)} aria-label="关闭">×</button></header>
        <div className="exchange-summary"><span>任务类型<strong>{taskDescription(exportTarget.task_type)}</strong></span><span>图片<strong>{exportTarget.image_count} 张</strong></span><span>已标注<strong>{exportTarget.annotated_image_count} 张</strong></span></div>
        <section><span className="exchange-label">导出格式</span><div className="format-option-grid"><button className={exportFormat === "yolo" ? "format-option selected" : "format-option"} onClick={() => setExportFormat("yolo")}><strong>YOLO ZIP</strong><span>标准 YOLO 目录、标签与 data.yaml</span></button>{["detect", "segment"].includes(exportTarget.task_type) && <button className={exportFormat === "coco" ? "format-option selected" : "format-option"} onClick={() => setExportFormat("coco")}><strong>COCO ZIP</strong><span>annotations.json 与原始图片</span></button>}</div></section>
        <footer className="data-exchange-footer"><span>下载文件会由浏览器保存到默认下载目录。</span><div><button className="button" onClick={() => setExportTarget(undefined)}>取消</button><a className="button primary" href={exportUrl ?? undefined} onClick={() => setExportTarget(undefined)}>下载 {exportFormat.toUpperCase()} ZIP</a></div></footer>
      </section>
    </div>}
    {deleteTarget && <div className="modal-backdrop" role="presentation" onMouseDown={() => setDeleteTarget(undefined)}>
      <section className="dataset-dialog dataset-delete-dialog" role="alertdialog" aria-modal="true" aria-labelledby="dataset-delete-dialog-title" aria-describedby="dataset-delete-dialog-description" onMouseDown={(event) => event.stopPropagation()}>
        <header><div><span className="eyebrow">DELETE DATASET</span><h2 id="dataset-delete-dialog-title">删除数据集“{deleteTarget.name}”？</h2><p id="dataset-delete-dialog-description">这会永久删除该数据集的 {deleteTarget.image_count} 张图片、类别和标注，且无法撤销。</p></div><button className="icon-button" onClick={() => setDeleteTarget(undefined)} aria-label="关闭">×</button></header>
        <footer><button className="button" disabled={props.busy} onClick={() => setDeleteTarget(undefined)}>取消</button><button className="button danger" disabled={props.busy} onClick={() => { props.onDelete(deleteTarget); setDeleteTarget(undefined); }}>确认删除</button></footer>
      </section>
    </div>}
  </main>;
}

function CardReport({ children, onClose }: { children: ReactNode; onClose: () => void }) { return <div className="dataset-card-report"><button className="dataset-card-report-close" onClick={onClose}>收起结果</button>{children}</div>; }
function QualityPanel({ report, compact = false }: { report: DatasetQualityReport; compact?: boolean }) { return <section className={compact ? "quality-panel compact-quality-panel" : "quality-panel"}><div className="quality-summary"><span><small>标注覆盖率</small><strong>{Math.round(report.summary.coverage * 100)}%</strong></span><span><small>标注总数</small><strong>{report.summary.annotation_count}</strong></span><span><small>小目标</small><strong>{report.summary.small_object_count}</strong></span><span><small>问题</small><strong>{report.issues.length}</strong></span></div>{!compact && <div className="quality-grid"><div><h3>类别分布</h3>{report.class_distribution.map((item) => <p key={item.class_id}><span>{item.class_index}. {item.name}</span><b>{item.count}</b><i><em style={{ width: `${Math.max(item.ratio * 100, item.count ? 3 : 0)}%` }} /></i></p>)}</div><div><h3>需要关注</h3>{report.issues.slice(0, 5).map((item, index) => <p key={`${item.type}-${index}`}><b>{item.level}</b><span>{item.message}</span></p>)}{!report.issues.length && <p>当前未发现需要关注的问题。</p>}</div></div>}</section>; }
function DuplicatePanel({ report, compact = false }: { report: DuplicateReport; compact?: boolean }) { return <section className={compact ? "quality-panel compact-quality-panel" : "quality-panel"}><div className="quality-summary"><span><small>精确重复</small><strong>{report.duplicate}</strong></span><span><small>相似图片</small><strong>{report.similar}</strong></span><span><small>无效图片</small><strong>{report.invalid_images}</strong></span><span><small>分析图片</small><strong>{report.images}</strong></span></div>{!compact && <div className="quality-grid"><div><h3>相似性分组</h3>{report.groups.slice(0, 6).map((item, index) => <p key={index}><span>{item.kind === "exact" ? "精确重复" : "相似"} · {item.image_ids.length} 张</span><b>{(item.score * 100).toFixed(0)}%</b></p>)}{!report.groups.length && <p>未发现重复或相似图片。</p>}</div><div><h3>处理建议</h3><p>重复检测为只读报告，不会删除任何图片。</p><p>相似图应由你在标注和 split 前人工决定是否保留。</p></div></div>}</section>; }


function ValidationPanel({ report, compact = false }: { report: ValidationReport; compact?: boolean }) {
  return <div className={`${report.valid ? "validation valid" : "validation invalid"}${compact ? " compact-validation" : ""}`}><strong>{report.valid ? "校验通过" : "发现需要处理的问题"}</strong><span>{report.error_count} errors · {report.warning_count} warnings</span>{!compact && report.issues.slice(0, 3).map((issue) => <small key={`${issue.code}-${issue.image_id ?? "dataset"}`}>{issue.level === "error" ? "!" : "·"} {issue.message}</small>)}</div>;
}

const CLASS_COLORS = ["#ef4444", "#22c55e", "#3b82f6", "#f59e0b", "#a855f7", "#14b8a6", "#f97316", "#06b6d4", "#ec4899"];
const IMAGE_SPLIT_FILTERS: Array<{ value: SplitName | ""; label: string }> = [
  { value: "", label: "全部" },
  { value: "train", label: "train" },
  { value: "val", label: "val" },
  { value: "test", label: "test" },
];

interface AnnotationViewProps {
  dataset: Dataset;
  image: ImageItem;
  images?: ImageItem[];
  imageSplitFilter?: SplitName | "";
  onImageSplitFilterChange?: (split: SplitName | "") => void;
  onImageSelect?: (image: ImageItem) => void;
  classes: ClassLabel[];
  annotations: Annotation[];
  activeClassId: string;
  onClassChange: (id: string) => void;
  onBack: () => void;
  onPrevious?: () => void;
  onNext?: () => void;
  hasPrevious?: boolean;
  hasNext?: boolean;
  onSave: (drafts: AnnotationDraft[]) => void | Promise<void>;
  onDirtyChange?: (dirty: boolean) => void;
  onCreateClass?: (name: string, color: string) => Promise<ClassLabel | undefined>;
  onSam: (box: BBox) => Promise<SamPrediction>;
  onSamPoints: (points: [number, number][]) => Promise<SamPrediction>;
  busy: boolean;
  samCapabilities?: SamCapabilities;
}

export function AnnotationView(props: AnnotationViewProps) {
  const savedDrafts = useMemo(() => props.annotations.map(toAnnotationDraft), [props.annotations]);
  const [edits, setEdits] = useState<AnnotationDraft[]>();
  const [saving, setSaving] = useState(false);
  const drafts = edits ?? savedDrafts;
  const [selectedAnnotationId, setSelectedAnnotationId] = useState<string | null>(null);
  const [newClassName, setNewClassName] = useState("");
  const [newClassColor, setNewClassColor] = useState(CLASS_COLORS[0]);
  const [showClassForm, setShowClassForm] = useState(props.classes.length === 0);
  const [classError, setClassError] = useState("");
  const [imagePage, setImagePage] = useState(0);
  const [localFilter, setLocalFilter] = useState<SplitName | "">("");
  const imageSplitFilter = props.imageSplitFilter ?? localFilter;
  const setImageSplitFilter = props.onImageSplitFilterChange ?? setLocalFilter;
  const isDirty = edits !== undefined && (saving || JSON.stringify(edits.map(stripDraftId)) !== JSON.stringify(savedDrafts.map(stripDraftId)));
  useLayoutEffect(() => props.onDirtyChange?.(isDirty), [isDirty, props.onDirtyChange]);
  const selectedClass = props.classes.find((item) => item.id === props.activeClassId);
  const activeClassId = selectedClass?.id ?? props.classes[0]?.id ?? "";
  useEffect(() => {
    if (activeClassId && activeClassId !== props.activeClassId) props.onClassChange(activeClassId);
  }, [activeClassId, props.activeClassId, props.onClassChange]);
  useEffect(() => {
    if (props.classes.length === 0) setShowClassForm(true);
    if (props.classes.length > 0 && !props.classes.some((item) => item.id === props.activeClassId)) setShowClassForm(false);
  }, [props.classes, props.activeClassId]);
  const filteredImages = (props.images ?? []).filter((item) => !imageSplitFilter || item.split === imageSplitFilter);
  const imageCount = filteredImages.length;
  const imagePageCount = Math.max(1, Math.ceil(imageCount / ANNOTATION_IMAGE_PAGE_SIZE));
  useEffect(() => setImagePage(0), [imageSplitFilter]);
  useEffect(() => {
    if (!filteredImages.length) {
      setImagePage(0);
      return;
    }
    const imageIndex = filteredImages.findIndex((item) => item.id === props.image.id);
    if (imageIndex >= 0) setImagePage(Math.min(Math.floor(imageIndex / ANNOTATION_IMAGE_PAGE_SIZE), imagePageCount - 1));
  }, [props.image.id, props.images, imageSplitFilter, imagePageCount]);
  const addSamSuggestion = async (prediction: Promise<SamPrediction>) => {
    try {
      const suggestion = await prediction;
      setEdits((items) => [...(items ?? savedDrafts), { id: newDraftId(), class_id: suggestion.class_id, type: "polygon", polygon: suggestion.polygon, source: suggestion.backend_used === "ultralytics_sam" ? "sam" : "manual" }]);
    } catch {
      // The page-level request handler has already surfaced the error.
    }
  };
  const requestSam = (box: BBox) => addSamSuggestion(props.onSam(box));
  const requestSamPoints = (points: [number, number][]) => addSamSuggestion(props.onSamPoints(points));
  const saveDrafts = () => {
    const saved = props.onSave(drafts);
    if (!saved) return;
    setSaving(true);
    // Clear only the edits that the server acknowledged. The user can keep
    // editing this image while the request is in flight.
    void saved.then(() => setEdits((current) => current === edits ? undefined : current), () => undefined)
      .finally(() => setSaving(false));
  };
  const annotated = drafts.map((draft, index) => { const classItem = props.classes.find((item) => item.id === draft.class_id); return { ...draft, id: draft.id ?? `draft-${index}`, image_id: props.image.id, dataset_id: props.dataset.id, class_index: classItem?.class_index ?? 0, label: classItem?.name ?? "未选择类别", color: classItem?.color ?? "#f97316", created_at: "", updated_at: "" }; }) as Annotation[];
  const chooseClass = (classId: string) => setEdits([{ class_id: classId, type: "classify", source: "manual" }]);
  const changeDraftClass = (index: number, classId: string) => setEdits((items) => (items ?? savedDrafts).map((item, itemIndex) => itemIndex === index ? { ...item, class_id: classId } : item));
  const deleteAnnotation = (id: string) => {
    setEdits((items) => (items ?? savedDrafts).filter((item, index) => draftId(item, index) !== id));
    setSelectedAnnotationId(null);
  };
  const addClass = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const name = newClassName.trim();
    if (!name || !props.onCreateClass) return;
    setClassError("");
    let created: ClassLabel | undefined;
    try {
      created = await props.onCreateClass(name, newClassColor);
    } catch (reason) {
      setClassError(errorMessage(reason));
      return;
    }
    if (!created) return;
    setNewClassName("");
    setNewClassColor(CLASS_COLORS[(created.class_index + 1) % CLASS_COLORS.length]);
    setShowClassForm(false);
  };
  useEffect(() => {
    if (selectedAnnotationId && !annotated.some((item) => item.id === selectedAnnotationId)) setSelectedAnnotationId(null);
  }, [annotated, selectedAnnotationId]);
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.target instanceof HTMLInputElement || event.target instanceof HTMLTextAreaElement || event.target instanceof HTMLSelectElement) return;
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "s") {
        event.preventDefault();
        if (!props.busy) saveDrafts();
        return;
      }
      if (props.busy) return;
      if ((event.key === "Delete" || event.key === "Backspace") && selectedAnnotationId) {
        event.preventDefault();
        deleteAnnotation(selectedAnnotationId);
      }
      if (event.key === "Escape") setSelectedAnnotationId(null);
      if (event.key === "ArrowLeft" && props.hasPrevious) props.onPrevious?.();
      if (event.key === "ArrowRight" && props.hasNext) props.onNext?.();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [drafts, props, selectedAnnotationId]);
  return <main className="annotation-layout"><div className="annotation-head"><button className="button" onClick={props.onBack}>← 返回数据集</button><div><span className="eyebrow">{props.dataset.name} / {props.dataset.task_type}</span><h1>{props.image.file_name}</h1><p className="muted">←/→ 切换图片 · ⌘/Ctrl+S 保存 <span className={`annotation-save-state${isDirty ? " dirty" : ""}`} role="status">· {isDirty ? "未保存修改" : "已保存"}</span></p></div><div className="annotation-navigation" aria-label="图片导航">{props.onPrevious && <button className="button" disabled={props.busy || !props.hasPrevious} title="上一张（←）" onClick={props.onPrevious}>← 上一张</button>}{props.onNext && <button className="button" disabled={props.busy || !props.hasNext} title="下一张（→）" onClick={props.onNext}>下一张 →</button>}</div><div className="annotation-actions"><select aria-label="当前类别" value={activeClassId} disabled={!props.classes.length} onChange={(event) => props.onClassChange(event.target.value)}>{!props.classes.length && <option value="">请先新增类别</option>}{props.classes.map((item) => <option key={item.id} value={item.id}>{item.class_index}: {item.name}</option>)}</select><button className="button primary" disabled={props.busy || !activeClassId} onClick={saveDrafts}>保存标注</button></div></div><div className="annotation-body">
    {props.images && props.images.length > 0 && <aside className="annotation-image-sidebar panel"><div className="annotation-list-heading"><span className="eyebrow">DATASET IMAGES</span><strong>{imageCount} 张图片</strong></div><div className="annotation-image-split-tabs" role="tablist" aria-label="按数据集 split 筛选图片">{IMAGE_SPLIT_FILTERS.map((filter) => <button key={filter.value || "all"} type="button" role="tab" aria-selected={imageSplitFilter === filter.value} className={imageSplitFilter === filter.value ? "active" : ""} onClick={() => setImageSplitFilter(filter.value)}>{filter.label}</button>)}</div><div className="annotation-image-list">{filteredImages.slice(imagePage * ANNOTATION_IMAGE_PAGE_SIZE, (imagePage + 1) * ANNOTATION_IMAGE_PAGE_SIZE).map((item, index) => { const absoluteIndex = imagePage * ANNOTATION_IMAGE_PAGE_SIZE + index; return <button key={item.id} className={item.id === props.image.id ? "annotation-image-item active" : "annotation-image-item"} aria-label={`选择图片 ${item.file_name}`} onClick={() => props.onImageSelect?.(item)}><img src={apiUrl(item.file_url)} alt="" /><span className="annotation-image-copy"><strong>{String(absoluteIndex + 1).padStart(2, "0")} · {item.file_name}</strong><small className={item.status === "annotated" ? "annotated" : "unannotated"}>{item.split} · {item.status === "annotated" ? "已标注" : "未标注"}</small></span></button>; })}{!filteredImages.length && <p className="annotation-empty-state">当前 split 没有图片。</p>}</div>{imagePageCount > 1 && <div className="annotation-image-pagination"><button className="button" disabled={imagePage === 0} onClick={() => setImagePage((page) => Math.max(0, page - 1))}>上一页</button><span>第 {imagePage + 1} / {imagePageCount} 页</span><button className="button" disabled={imagePage >= imagePageCount - 1} onClick={() => setImagePage((page) => Math.min(imagePageCount - 1, page + 1))}>下一页</button></div>}</aside>}
    <div className="annotation-canvas-column">{props.dataset.task_type === "classify" ? <section className="canvas-card classification-card"><span className="eyebrow">IMAGE CLASSIFICATION</span><h2>选择这张图片的唯一类别</h2><p className="hint">分类数据集每张图片只能保存一个类别，训练时会按 train/类别名/图片 导出。</p>{props.classes.length ? <div className="class-strip">{props.classes.map((item) => <button key={item.id} className={drafts[0]?.class_id === item.id ? "class-chip active" : "class-chip"} onClick={() => chooseClass(item.id)}><i style={{ background: item.color }} />{item.class_index}: {item.name}</button>)}</div> : <p className="annotation-empty-state">还没有类别，请在右侧“类别”面板中新增一个类别。</p>}</section> : <AnnotationCanvas image={props.image} classes={props.classes} annotations={annotated} activeClassId={activeClassId} selectedAnnotationId={selectedAnnotationId} onSelectAnnotation={setSelectedAnnotationId} taskType={props.dataset.task_type} onChange={setEdits} onSamBox={props.dataset.task_type === "segment" && activeClassId ? requestSam : undefined} onSamPoints={props.dataset.task_type === "segment" && activeClassId ? requestSamPoints : undefined} samBusy={props.busy} samCapabilities={props.samCapabilities} />}</div>
    <aside className="annotation-sidebar panel"><section className="annotation-class-manager"><div className="annotation-sidebar-heading"><div><span className="eyebrow">LABEL CLASSES</span><h2>{props.classes.length} 个类别</h2></div><button type="button" className="button" disabled={props.busy || !props.onCreateClass} onClick={() => setShowClassForm((value) => !value)}>{showClassForm ? "收起" : "+ 新增类别"}</button></div>{showClassForm && <form className="annotation-class-form" onSubmit={(event) => void addClass(event)}><label><span>类别名称</span><input autoFocus value={newClassName} placeholder="例如：person" onChange={(event) => setNewClassName(event.target.value)} /></label><div className="annotation-class-form-row"><label><span>颜色</span><input aria-label="类别颜色" type="color" value={newClassColor} onChange={(event) => setNewClassColor(event.target.value)} /></label><button className="button primary" type="submit" disabled={props.busy || !newClassName.trim()}>添加</button></div>{classError && <small className="annotation-form-error">{classError}</small>}</form>}<div className="annotation-class-list">{props.classes.map((item) => <button type="button" key={item.id} className={`annotation-class-item${item.id === activeClassId ? " active" : ""}`} onClick={() => props.onClassChange(item.id)}><i style={{ background: item.color }} /><span><strong>{item.class_index}. {item.name}</strong><small>{item.id === activeClassId ? "当前绘制类别" : "点击切换"}</small></span></button>)}{!props.classes.length && <p className="muted">先新增一个类别，标注对象就不会再显示为“未选择类别”。</p>}</div></section><section className="annotation-shape-list"><div className="annotation-sidebar-heading"><div><span className="eyebrow">SAVED SHAPES</span><h2>{drafts.length} 个标注</h2></div></div>{drafts.map((draft, index) => { const id = draftId(draft, index); return <div className={`shape-row${id === selectedAnnotationId ? " active" : ""}`} key={id} role="button" tabIndex={0} onClick={() => setSelectedAnnotationId(id)} onKeyDown={(event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); setSelectedAnnotationId(id); } }}><span className="shape-index">{index + 1}</span><div><select className="shape-class-select" aria-label={`标注 ${index + 1} 类别`} value={draft.class_id} disabled={!props.classes.length} onClick={(event) => event.stopPropagation()} onChange={(event) => changeDraftClass(index, event.target.value)}>{!props.classes.length && <option value="">未选择类别</option>}{props.classes.map((item) => <option key={item.id} value={item.id}>{item.class_index}: {item.name}</option>)}</select><small>{annotationLabel(draft.type)}</small></div><button type="button" className="annotation-delete-button" aria-label={`删除标注 ${index + 1}`} title="删除此标注" onClick={(event) => { event.stopPropagation(); deleteAnnotation(id); }} onKeyDown={(event) => event.stopPropagation()}><TrashIcon /></button></div>; })}{!drafts.length && <p className="muted">{props.dataset.task_type === "classify" ? "请选择一个类别。" : "在图片上拖拽或点击创建标注。"}</p>}</section></aside></div></main>;
}

function errorMessage(reason: unknown): string { return reason instanceof Error ? reason.message : "操作失败，请检查后端服务。"; }
function annotationLabel(type: Annotation["type"]): string { return ({ bbox: "Bounding box", polygon: "Polygon", obb: "Oriented bounding box", classify: "Image classification" })[type]; }
function taskDescription(taskType: TaskType): string { return ({ detect: "目标检测 · Bounding Box", segment: "实例分割 · Polygon / SAM", obb: "旋转框检测 · OBB", classify: "图像分类" })[taskType]; }
function draftId(draft: AnnotationDraft, index: number): string { return draft.id ?? `draft-${index}`; }
function stripDraftId(draft: AnnotationDraft): Omit<AnnotationDraft, "id"> { const { id: _id, ...payload } = draft; return payload; }
function newDraftId(): string { return `draft-${Date.now()}-${Math.random().toString(16).slice(2)}`; }
function toAnnotationDraft(item: Annotation): AnnotationDraft {
  return { id: item.id, class_id: item.class_id, type: item.type, bbox: item.bbox ?? undefined, polygon: item.polygon ?? undefined, obb: item.obb ?? undefined, source: item.source };
}
function TrashIcon() { return <svg viewBox="0 0 24 24" width="15" height="15" aria-hidden="true"><path d="M3 6h18M19 6v14H5V6m3 0V4h8v2M10 11v6M14 11v6" fill="none" stroke="currentColor" strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.8" /></svg>; }
