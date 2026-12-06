import { useCallback, useEffect, useRef, useState } from "react";
import { cancelJob, getJob } from "../api";
import type { Job } from "../types";

export function useJob() {
  const [job, setJob] = useState<Job | null>(null);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const timer = useRef<number | null>(null);
  const activeId = useRef<string | null>(null);

  const stopPolling = useCallback(() => {
    if (timer.current !== null) {
      window.clearInterval(timer.current);
      timer.current = null;
    }
  }, []);

  const poll = useCallback(
    async (id: string) => {
      try {
        const next = await getJob(id, false);
        setJob(next);
        if (["completed", "failed", "cancelled"].includes(next.status)) {
          stopPolling();
          activeId.current = null;
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : "No se pudo consultar el trabajo.");
        stopPolling();
      }
    },
    [stopPolling],
  );

  const begin = useCallback(
    async (starter: () => Promise<Job>) => {
      setStarting(true);
      setError(null);
      setJob(null);
      stopPolling();
      try {
        const created = await starter();
        setJob(created);
        activeId.current = created.id;
        stopPolling();
        timer.current = window.setInterval(() => {
          if (activeId.current) void poll(activeId.current);
        }, 1200);
        void poll(created.id);
      } catch (err) {
        setError(err instanceof Error ? err.message : "No se pudo iniciar el experimento.");
      } finally {
        setStarting(false);
      }
    },
    [poll, stopPolling],
  );

  const cancel = useCallback(async () => {
    if (!job || ["completed", "failed", "cancelled"].includes(job.status)) return;
    try {
      await cancelJob(job.id);
      await poll(job.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "No se pudo cancelar.");
    }
  }, [job, poll]);

  useEffect(
    () => () => {
      stopPolling();
    },
    [stopPolling],
  );

  return { job, starting, error, begin, cancel, setJob };
}
