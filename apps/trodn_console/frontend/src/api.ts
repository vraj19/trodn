import type { Procedure, ProcedureDetail } from "./types";

const API_BASE =
  import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

async function request<T>(
  path: string,
  signal?: AbortSignal,
): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, { signal });

  if (!response.ok) {
    throw new Error(`API request failed: ${response.status}`);
  }

  return response.json() as Promise<T>;
}

export function getProcedures(
  query = "",
  status = "",
  signal?: AbortSignal,
  origin = "",
): Promise<Procedure[]> {
  const params = new URLSearchParams();

  if (query.trim()) {
    params.set("query", query.trim());
  }

  if (status) {
    params.set("status", status);
  }

  if (origin) {
    params.set("origin", origin);
  }

  const suffix = params.toString()
    ? `?${params.toString()}`
    : "";

  return request<Procedure[]>(`/api/procedures${suffix}`, signal);
}

export function getProcedure(
  id: string,
  signal?: AbortSignal,
): Promise<ProcedureDetail> {
  return request<ProcedureDetail>(
    `/api/procedures/${encodeURIComponent(id)}`,
    signal,
  );
}