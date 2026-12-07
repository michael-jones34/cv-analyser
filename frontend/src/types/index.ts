// Mirrors the Pydantic models in backend/app/main.py and conversation.py.

export interface Ranking {
  document_id: string;
  /** Textual similarity used for ordering. Not a suitability percentage. */
  score: number;
}

export interface ShortlistRequest {
  cv_document_id: string;
}

export interface ShortlistResponse {
  rankings: Ranking[];
}

export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
}

export interface ChatRequest {
  cv_document_id: string;
  jd_document_id: string;
  messages: ChatMessage[];
}

export interface ChatResponse {
  reply: string;
}
