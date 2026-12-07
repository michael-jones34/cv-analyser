import type {
  ChatRequest,
  ChatResponse,
  ShortlistRequest,
  ShortlistResponse,
} from "@/types";

// Referenced in full so that Next.js can inline it at build time.
const API_URL = (
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000"
).replace(/\/+$/, "");

// Limits enforced by the backend.
export const MAX_MESSAGES = 40;
export const MAX_MESSAGE_CHARS = 20_000;

/** FastAPI sends `detail` as a string (404, 502) or a list of errors (422). */
async function errorMessage(response: Response): Promise<string> {
  const fallback = `The request failed (HTTP ${response.status}).`;
  try {
    const { detail } = (await response.json()) as { detail?: unknown };
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      const messages = detail.map((item: { msg?: string }) => item.msg);
      return messages.filter(Boolean).join("; ") || fallback;
    }
  } catch {
    // The body was not JSON.
  }
  return fallback;
}

async function post<T>(
  path: string,
  body: ShortlistRequest | ChatRequest,
  signal?: AbortSignal,
): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_URL}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    });
  } catch (cause) {
    // Network and CORS failures look the same to the browser.
    throw new Error(
      `Could not reach the backend at ${API_URL}. Check that it is running.`,
      { cause },
    );
  }
  if (!response.ok) throw new Error(await errorMessage(response));
  return (await response.json()) as T;
}

export function fetchShortlist(
  request: ShortlistRequest,
  signal?: AbortSignal,
): Promise<ShortlistResponse> {
  return post<ShortlistResponse>("/shortlist", request, signal);
}

export function sendChat(
  request: ChatRequest,
  signal?: AbortSignal,
): Promise<ChatResponse> {
  return post<ChatResponse>("/chat", request, signal);
}
