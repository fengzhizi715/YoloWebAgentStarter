import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { useLeaveConfirm } from "./components/useLeaveConfirm";
import type { AgentPageContext } from "./pages/AgentView";

const views = ["workspace", "annotation", "training", "models", "agent", "settings-llm", "settings-sam", "settings-language", "logs"] as const;
type View = (typeof views)[number];

export type WorkspaceRoute = {
  view: View;
  datasetId?: string;
  imageId?: string;
  agentContext?: AgentPageContext;
};

const positionKey = "ywaWorkspacePosition";
const agentContextKey = "ywaAgentContext";

function readRoute(): WorkspaceRoute {
  const params = new URLSearchParams(window.location.search);
  const requestedView = params.get("view");
  const view = views.find((item) => item === requestedView) ?? "workspace";
  return {
    view,
    datasetId: params.get("dataset") || undefined,
    imageId: view === "annotation" ? params.get("image") || undefined : undefined,
    agentContext: view === "agent" ? window.history.state?.[agentContextKey] : undefined,
  };
}

function writeRoute(route: WorkspaceRoute, position: number, replace: boolean) {
  const url = new URL(window.location.href);
  if (route.view === "workspace") url.searchParams.delete("view");
  else url.searchParams.set("view", route.view);
  if (route.datasetId) url.searchParams.set("dataset", route.datasetId);
  else url.searchParams.delete("dataset");
  if (route.imageId) url.searchParams.set("image", route.imageId);
  else url.searchParams.delete("image");

  const state = { ...window.history.state, [positionKey]: position };
  if (route.agentContext) state[agentContextKey] = route.agentContext;
  else delete state[agentContextKey];
  if (replace) window.history.replaceState(state, "", url);
  else window.history.pushState(state, "", url);
}

function sameRoute(left: WorkspaceRoute, right: WorkspaceRoute) {
  return left.view === right.view && left.datasetId === right.datasetId && left.imageId === right.imageId
    && left.agentContext?.dataset?.id === right.agentContext?.dataset?.id
    && left.agentContext?.trainingTask?.id === right.agentContext?.trainingTask?.id
    && left.agentContext?.model?.id === right.agentContext?.model?.id;
}

function historyPosition(state: unknown): number | undefined {
  if (!state || typeof state !== "object" || !(positionKey in state)) return undefined;
  const position = state[positionKey];
  return typeof position === "number" && Number.isSafeInteger(position) ? position : undefined;
}

export function useWorkspaceNavigation(onChange: () => void) {
  const [route, setRoute] = useState(readRoute);
  const current = useRef(route);
  const position = useRef(historyPosition(window.history.state) ?? 0);
  const returning = useRef<{ position: number; restored: () => void }>();
  const approvedPop = useRef<number>();
  const [annotationDirty, setAnnotationDirty] = useState(false);
  const shouldConfirm = route.view === "annotation" && annotationDirty;
  const { requestLeave, dialog } = useLeaveConfirm(shouldConfirm);

  const apply = useCallback((next: WorkspaceRoute, nextPosition: number) => {
    position.current = nextPosition;
    if (sameRoute(current.current, next)) return;
    current.current = next;
    setRoute(next);
    setAnnotationDirty(false);
    onChange();
  }, [onChange]);

  const navigate = useCallback((next: WorkspaceRoute, replace = false) => {
    if (sameRoute(current.current, next)) return;
    requestLeave(() => {
      const nextPosition = position.current + (replace ? 0 : 1);
      writeRoute(next, nextPosition, replace);
      apply(next, nextPosition);
    });
  }, [apply, requestLeave]);

  useEffect(() => {
    if (historyPosition(window.history.state) === undefined) {
      writeRoute(current.current, position.current, true);
    }
  }, []);

  useLayoutEffect(() => {
    const onPop = (event: PopStateEvent) => {
      const next = readRoute();
      const nextPosition = historyPosition(event.state);
      const returnEntry = returning.current;
      if (returnEntry && nextPosition === returnEntry.position && sameRoute(current.current, next)) {
        returning.current = undefined;
        returnEntry.restored();
        return;
      }
      const approved = nextPosition !== undefined && nextPosition === approvedPop.current;
      approvedPop.current = undefined;

      if (shouldConfirm && !approved && !sameRoute(current.current, next)) {
        const delta = (nextPosition ?? position.current) - position.current;
        if (delta && nextPosition !== undefined) {
          // Restore the current entry while the dialog is open. Reuse the
          // original Back/Forward entry if the user confirms.
          returning.current = {
            position: position.current,
            restored: () => requestLeave(() => {
              approvedPop.current = nextPosition;
              window.history.go(delta);
            }),
          };
          window.history.go(-delta);
        } else {
          writeRoute(current.current, position.current, true);
          navigate(next, true);
        }
        return;
      }

      if (nextPosition === undefined) writeRoute(next, position.current, true);
      apply(next, nextPosition ?? position.current);
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, [apply, navigate, requestLeave, shouldConfirm]);

  return { route, current, navigate, setAnnotationDirty, dialog };
}
