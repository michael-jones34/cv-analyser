// Mirrors the Pydantic models in backend/app/main.py and conversation.py.

export interface CvChunk {
  chunk_id: string;
  chunk_index: number;
  section: string;
  text: string;
}

export interface Match {
  jd_chunk_id: string;
  section: string;
  text: string;
  distance: number;
  similarity: number;
}

export interface BreakdownEntry {
  cv_chunk_id: string;
  /** The match's similarity, or 0 when nothing was retrieved. */
  contribution: number;
  match: Match | null;
}

export interface Ranking {
  document_id: string;
  /** Textual similarity used for ordering. Not a suitability percentage. */
  score: number;
  /** One entry per CV chunk, in the order of ShortlistResponse.cv_chunks. */
  breakdown: BreakdownEntry[];
}

export interface ShortlistRequest {
  cv_document_id: string;
}

export interface ShortlistResponse {
  cv_chunks: CvChunk[];
  rankings: Ranking[];
}

export interface SourceDocument {
  document_id: string;
  title: string;
  /** The complete Markdown source. */
  content: string;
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
