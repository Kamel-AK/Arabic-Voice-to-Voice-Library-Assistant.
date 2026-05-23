import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { assistantApi, buildEventsSocketUrl } from "../lib/apiClient";

const RECONNECT_DELAY_MS = 1200;

function normalizeState(state = "") {
  return String(state).trim().replace(/^\[|\]$/g, "").toLowerCase();
}

function stateToMood(state = "") {
  const normalized = normalizeState(state);
  if (normalized.startsWith("listening")) return "listening";
  if (normalized.startsWith("thinking")) return "thinking";
  if (normalized.startsWith("speaking")) return "speaking";
  if (normalized.startsWith("startup") || normalized.startsWith("starting")) return "loading";
  if (normalized.startsWith("error")) return "error";
  return "idle";
}

function faceModeToMood(mode = "") {
  if (["idle", "listening", "thinking", "speaking", "loading", "error"].includes(mode)) {
    return mode;
  }
  return stateToMood(mode);
}

function isSettledState(state = "") {
  const normalized = normalizeState(state);
  return normalized.startsWith("listening") || normalized === "stopped" || normalized.startsWith("error");
}

export default function useFastApiAssistant({ autoStart = true } = {}) {
  const socketRef = useRef(null);
  const reconnectTimerRef = useRef(null);
  const autoStartRequestedRef = useRef(false);

  const [connectionState, setConnectionState] = useState("connecting");
  const [backendStatus, setBackendStatus] = useState(null);
  const [metrics, setMetrics] = useState({});
  const [faceMode, setFaceMode] = useState("idle");
  const [lastUserText, setLastUserText] = useState("");
  const [assistantText, setAssistantText] = useState("");
  const [error, setError] = useState("");
  const [requestPending, setRequestPending] = useState(false);

  const applyStatus = useCallback((status) => {
    if (!status) return;

    setBackendStatus((current) => ({ ...(current || {}), ...status }));
    if (status.state) setFaceMode(stateToMood(status.state));
    if (status.last_user_text) setLastUserText(status.last_user_text);
    if (status.last_assistant_text) setAssistantText(status.last_assistant_text);
  }, []);

  const start = useCallback(async () => {
    setError("");
    const status = await assistantApi.start();
    applyStatus(status);
    return status;
  }, [applyStatus]);

  const stop = useCallback(async () => {
    setRequestPending(false);
    const status = await assistantApi.stop();
    applyStatus(status);
    return status;
  }, [applyStatus]);

  const interrupt = useCallback(async () => {
    setRequestPending(false);
    const status = await assistantApi.interrupt();
    applyStatus(status);
    return status;
  }, [applyStatus]);

  const submitText = useCallback(
    async (text) => {
      const cleanText = text.trim();
      if (!cleanText) return null;

      setError("");
      setRequestPending(true);
      setLastUserText(cleanText);
      setAssistantText("");
      setFaceMode("thinking");

      try {
        const status = await assistantApi.submitText(cleanText);
        applyStatus(status);
        return status;
      } catch (submitError) {
        setRequestPending(false);
        setFaceMode("error");
        setError(submitError.message || "تعذر إرسال الطلب إلى الخادم.");
        throw submitError;
      }
    },
    [applyStatus]
  );

  useEffect(() => {
    let cancelled = false;

    async function boot() {
      try {
        await assistantApi.health();
        const status = await assistantApi.status();
        if (cancelled) return;

        applyStatus(status);
        setConnectionState((current) => (current === "connecting" ? "online" : current));

        if (autoStart && !status.running && !autoStartRequestedRef.current) {
          autoStartRequestedRef.current = true;
          start().catch((startError) => {
            if (!cancelled) setError(startError.message || "تعذر تشغيل الخادم.");
          });
        }
      } catch (bootError) {
        if (!cancelled) {
          setConnectionState("offline");
          setError(bootError.message || "الخادم غير متصل.");
        }
      }
    }

    boot();

    return () => {
      cancelled = true;
    };
  }, [applyStatus, autoStart, start]);

  useEffect(() => {
    let closedByHook = false;

    function handleEvent(event) {
      if (event.type === "status") {
        applyStatus(event.status);
        return;
      }

      if (event.type === "metric") {
        const nextMetrics = event.metrics || {};
        setMetrics(nextMetrics);
        if (nextMetrics.state) setFaceMode(stateToMood(nextMetrics.state));
        if (nextMetrics.last_user_text) setLastUserText(nextMetrics.last_user_text);
        if (typeof nextMetrics.last_assistant_text === "string") {
          setAssistantText(nextMetrics.last_assistant_text);
        }
        return;
      }

      if (event.type === "state") {
        const normalized = normalizeState(event.state);
        setBackendStatus((current) => ({
          ...(current || {}),
          state: event.state,
          running: normalized === "stopped" ? false : current?.running,
        }));
        setFaceMode(stateToMood(event.state));
        if (isSettledState(event.state)) setRequestPending(false);
        return;
      }

      if (event.type === "face") {
        setFaceMode(event.mode || "idle");
        return;
      }

      if (event.type === "transcript") {
        setLastUserText(event.text || "");
        return;
      }

      if (event.type === "assistant_text") {
        setAssistantText(event.text || "");
        return;
      }

      if (event.type === "error") {
        setRequestPending(false);
        setFaceMode("error");
        setError(event.message || "حدث خطأ في الخادم.");
      }
    }

    function connect() {
      window.clearTimeout(reconnectTimerRef.current);
      const socket = new WebSocket(buildEventsSocketUrl());
      socketRef.current = socket;

      socket.onopen = () => {
        setConnectionState("online");
        setError("");
      };

      socket.onmessage = (message) => {
        try {
          handleEvent(JSON.parse(message.data));
        } catch {
          setError("تعذر قراءة رسالة من الخادم.");
        }
      };

      socket.onerror = () => {
        setConnectionState("offline");
      };

      socket.onclose = () => {
        if (closedByHook) return;
        setConnectionState("offline");
        reconnectTimerRef.current = window.setTimeout(connect, RECONNECT_DELAY_MS);
      };
    }

    connect();

    return () => {
      closedByHook = true;
      window.clearTimeout(reconnectTimerRef.current);
      socketRef.current?.close();
    };
  }, [applyStatus]);

  const normalizedState = normalizeState(backendStatus?.state);
  const isStarting =
    normalizedState.startsWith("startup") || normalizedState.startsWith("starting");
  const isRunning = Boolean(backendStatus?.running);
  const isReady = isRunning && !isStarting;
  const backendMood = useMemo(
    () => (faceMode ? faceModeToMood(faceMode) : stateToMood(backendStatus?.state)),
    [backendStatus?.state, faceMode]
  );

  return {
    assistantText,
    backendMood,
    backendStatus,
    connectionState,
    error,
    interrupt,
    isReady,
    isRunning,
    isStarting,
    lastUserText,
    metrics,
    requestPending,
    start,
    stop,
    submitText,
  };
}
