const RAW_API_BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL ||
  process.env.NEXT_PUBLIC_API_URL ||
  "http://127.0.0.1:8000";

export const API_BASE_URL = RAW_API_BASE_URL.replace(/\/+$/, "");

const DEFAULT_TIMEOUT_MS = 120_000;

export type APIErrorKind =
  | "network"
  | "timeout"
  | "client"
  | "rate_limit"
  | "server"
  | "invalid_json"
  | "empty_response";

export interface FetchAPIOptions extends RequestInit {
  timeoutMs?: number;
  allowEmptyResponse?: boolean;
}

export class APIError extends Error {
  public kind: APIErrorKind;
  public detail?: string;

  constructor(
    public status: number,
    message: string,
    kind?: APIErrorKind,
    detail?: string
  ) {
    super(message);
    this.name = "APIError";
    this.kind =
      kind ??
      (status === 429
        ? "rate_limit"
        : status >= 500
          ? "server"
          : "client");
    this.detail = detail;
  }
}

function sanitizeErrorText(text: string): string {
  // Never expose Bearer tokens or API key patterns if echoed by upstream errors
  return text
    .replace(/Bearer\s+[A-Za-z0-9\-._~+/]+=*/gi, "Bearer [REDACTED]")
    .replace(/\bsk-[A-Za-z0-9\-_]{10,}\b/g, "[REDACTED_KEY]");
}

function extractBackendDetail(bodyText: string, contentType: string): string | undefined {
  const trimmed = bodyText.trim();
  if (!trimmed) return undefined;

  if (
    contentType.includes("text/html") ||
    /^<!doctype\s+html/i.test(trimmed) ||
    /^<html[\s>]/i.test(trimmed)
  ) {
    return undefined;
  }

  if (contentType.includes("application/json") || trimmed.startsWith("{") || trimmed.startsWith("[")) {
    try {
      const parsed = JSON.parse(trimmed) as Record<string, unknown>;
      if (typeof parsed.detail === "string" && parsed.detail.trim()) {
        return sanitizeErrorText(parsed.detail.trim());
      }
      if (parsed.detail !== undefined) {
        return sanitizeErrorText(JSON.stringify(parsed.detail));
      }
      if (typeof parsed.message === "string" && parsed.message.trim()) {
        return sanitizeErrorText(parsed.message.trim());
      }
      if (parsed.error && typeof parsed.error === "object") {
        const errObj = parsed.error as Record<string, unknown>;
        if (typeof errObj.message === "string" && errObj.message.trim()) {
          return sanitizeErrorText(errObj.message.trim());
        }
      }
    } catch {
      // Fall through to plain text handling
    }
  }

  return sanitizeErrorText(trimmed.slice(0, 400));
}

function formatHTTPError(status: number, bodyText: string, contentType: string): APIError {
  const detail = extractBackendDetail(bodyText, contentType);
  const isHtml =
    contentType.includes("text/html") ||
    /^<!doctype\s+html/i.test(bodyText.trim()) ||
    /^<html[\s>]/i.test(bodyText.trim());

  if (isHtml) {
    return new APIError(
      status,
      `Backend returned an unexpected HTML error page (HTTP ${status}).`,
      status >= 500 ? "server" : "client"
    );
  }

  if (status === 429) {
    return new APIError(
      status,
      detail || "Rate limit exceeded (HTTP 429). Please wait briefly and try again.",
      "rate_limit",
      detail
    );
  }

  if (status >= 400 && status < 500) {
    const defaults: Record<number, string> = {
      400: "Invalid request (HTTP 400).",
      401: "Authentication required (HTTP 401).",
      403: "Access forbidden (HTTP 403).",
      404: "Requested resource was not found (HTTP 404).",
      422: "Request validation failed (HTTP 422).",
    };
    return new APIError(
      status,
      detail || defaults[status] || `Client request error (HTTP ${status}).`,
      "client",
      detail
    );
  }

  return new APIError(
    status,
    detail || `Backend server error (HTTP ${status}).`,
    "server",
    detail
  );
}

export async function fetchAPI<T>(
  endpoint: string,
  options: FetchAPIOptions = {}
): Promise<T> {
  const normalizedEndpoint = endpoint.startsWith("/") ? endpoint : `/${endpoint}`;
  const url = `${API_BASE_URL}${normalizedEndpoint}`;
  const { timeoutMs = DEFAULT_TIMEOUT_MS, allowEmptyResponse = false, signal, ...fetchOptions } = options;

  const controller = new AbortController();
  let timedOut = false;

  const onExternalAbort = () => controller.abort();
  if (signal) {
    if (signal.aborted) {
      controller.abort();
    } else {
      signal.addEventListener("abort", onExternalAbort, { once: true });
    }
  }

  const timeoutId =
    timeoutMs > 0
      ? setTimeout(() => {
          timedOut = true;
          controller.abort();
        }, timeoutMs)
      : null;

  try {
    const response = await fetch(url, {
      ...fetchOptions,
      signal: controller.signal,
      headers: {
        ...(fetchOptions.body && !(fetchOptions.body instanceof FormData)
          ? { "Content-Type": "application/json" }
          : {}),
        ...fetchOptions.headers,
      },
    });

    const contentType = (response.headers.get("content-type") || "").toLowerCase();

    if (!response.ok) {
      const errorText = await response.text();
      throw formatHTTPError(response.status, errorText, contentType);
    }

    if (response.status === 204) {
      return {} as T;
    }

    const text = await response.text();
    if (!text || !text.trim()) {
      if (allowEmptyResponse) {
        return {} as T;
      }
      throw new APIError(
        response.status,
        `Backend returned an empty response (HTTP ${response.status}) for ${normalizedEndpoint}.`,
        "empty_response"
      );
    }

    if (
      contentType.includes("text/html") ||
      /^<!doctype\s+html/i.test(text.trim()) ||
      /^<html[\s>]/i.test(text.trim())
    ) {
      throw new APIError(
        response.status,
        `Backend returned HTML instead of JSON for ${normalizedEndpoint}. Check API_BASE_URL (${API_BASE_URL}).`,
        "invalid_json"
      );
    }

    try {
      return JSON.parse(text) as T;
    } catch {
      throw new APIError(
        response.status,
        `Invalid JSON response received from ${normalizedEndpoint}.`,
        "invalid_json"
      );
    }
  } catch (error) {
    if (error instanceof APIError) {
      throw error;
    }
    if (timedOut) {
      throw new APIError(
        408,
        `Request timed out after ${Math.round(timeoutMs / 1000)}s while connecting to ${API_BASE_URL}${normalizedEndpoint}.`,
        "timeout"
      );
    }
    if (error instanceof DOMException && error.name === "AbortError") {
      throw new APIError(0, "Request was cancelled.", "network");
    }
    if (error instanceof TypeError) {
      throw new APIError(
        0,
        `Unable to reach the backend at ${API_BASE_URL}. Ensure the FastAPI server is running and CORS allows this origin.`,
        "network"
      );
    }
    throw new APIError(
      0,
      error instanceof Error ? error.message : "Network error communicating with backend.",
      "network"
    );
  } finally {
    if (timeoutId !== null) {
      clearTimeout(timeoutId);
    }
    if (signal) {
      signal.removeEventListener("abort", onExternalAbort);
    }
  }
}
