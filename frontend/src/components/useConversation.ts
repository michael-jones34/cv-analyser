import { useCallback, useRef, useState } from "react";

import { MAX_MESSAGE_CHARS, MAX_MESSAGES, sendChat } from "@/lib/api";
import type { ChatMessage } from "@/types";

// Sent as the first user message of every conversation, but never displayed.
const OPENING_PROMPT = `Give me a substantive, balanced assessment of how I match this job description.

1. Identify my strongest areas of alignment, citing specific evidence from my CV.
2. Identify material gaps in experience or skills.
3. Distinguish what my CV states explicitly from what you reasonably infer.
4. Say how substantial each gap is and which ones matter most.
5. Finish with an overall assessment, qualified appropriately.

Use headings and bullet lists. Do not use tables in this or later replies.`;

interface Conversation {
  jobId: string | null;
  /** Completed turns only. When not empty, history[0] is the hidden prompt. */
  history: ChatMessage[];
  /** The user message awaiting a reply. */
  pending: string | null;
  error: string | null;
}

const NO_CONVERSATION: Conversation = {
  jobId: null,
  history: [],
  pending: null,
  error: null,
};

/** The backend rejects longer messages, so trim what is sent back to it. */
function withinLimit(message: ChatMessage): ChatMessage {
  if (message.content.length <= MAX_MESSAGE_CHARS) return message;
  const content = Array.from(message.content).slice(0, MAX_MESSAGE_CHARS).join("");
  return { ...message, content };
}

export function useConversation(cvId: string) {
  const [conversation, setConversation] = useState(NO_CONVERSATION);
  const [draft, setDraft] = useState("");
  const activeRequest = useRef<AbortController | null>(null);

  const request = useCallback(
    async (jobId: string, history: ChatMessage[], text: string) => {
      // A reply to a superseded request must not reach the current conversation.
      activeRequest.current?.abort();
      const controller = new AbortController();
      activeRequest.current = controller;
      setConversation({ jobId, history, pending: text, error: null });

      const messages: ChatMessage[] = [
        ...history,
        { role: "user", content: text },
      ];
      try {
        const { reply } = await sendChat(
          {
            cv_document_id: cvId,
            jd_document_id: jobId,
            messages: messages.map(withinLimit),
          },
          controller.signal,
        );
        if (controller.signal.aborted) return;
        setConversation({
          jobId,
          history: [...messages, { role: "assistant", content: reply }],
          pending: null,
          error: null,
        });
      } catch (error) {
        if (controller.signal.aborted) return;
        const message =
          error instanceof Error ? error.message : "Something went wrong.";
        setConversation({ jobId, history, pending: null, error: message });
        // Give a failed follow-up back to the user to resend or edit.
        if (history.length > 0) setDraft(text);
      }
    },
    [cvId],
  );

  /** Discard any current conversation and request the opening analysis. */
  const start = useCallback(
    (jobId: string) => {
      setDraft("");
      void request(jobId, [], OPENING_PROMPT);
    },
    [request],
  );

  const { jobId, history, pending, error } = conversation;
  // The next request holds the history plus one new message.
  const isFull = history.length + 1 > MAX_MESSAGES;

  function send() {
    const text = draft.trim();
    const canSend =
      jobId !== null &&
      history.length > 0 &&
      pending === null &&
      !isFull &&
      text.length > 0 &&
      text.length <= MAX_MESSAGE_CHARS;
    if (!canSend) return;
    setDraft("");
    void request(jobId, history, text);
  }

  return {
    jobId,
    /** What to display: everything except the hidden prompt. */
    messages: history.slice(1),
    hasAnalysis: history.length > 0,
    pending,
    error,
    isFull,
    draft,
    setDraft,
    send,
    start,
  };
}

export type ConversationController = ReturnType<typeof useConversation>;
