import { useEffect, useRef, type FormEvent, type KeyboardEvent } from "react";
import Markdown, { type Components } from "react-markdown";

import { MAX_MESSAGE_CHARS } from "@/lib/api";
import { jobTitle } from "@/lib/jobTitle";
import type { ChatMessage } from "@/types";

import styles from "./ConversationPanel.module.css";
import type { ConversationController } from "./useConversation";

// Keep reply headings below the page's own h1 and h2.
const MARKDOWN_COMPONENTS: Components = { h1: "h3", h2: "h3" };

function Message({ role, content }: ChatMessage) {
  const isUser = role === "user";
  return (
    <article
      className={isUser ? styles.userMessage : styles.assistantMessage}
      data-role={role}
    >
      <p className={styles.speaker}>{isUser ? "You" : "Assistant"}</p>
      {isUser ? (
        <p className={styles.userText}>{content}</p>
      ) : (
        <div className={styles.markdown}>
          {/* Raw HTML is not rendered. Images are blocked so that a reply
              cannot make the browser fetch an arbitrary URL. */}
          <Markdown
            components={MARKDOWN_COMPONENTS}
            disallowedElements={["img"]}
          >
            {content}
          </Markdown>
        </div>
      )}
    </article>
  );
}

export function ConversationPanel({
  conversation,
}: {
  conversation: ConversationController;
}) {
  const {
    jobId,
    messages,
    hasAnalysis,
    pending,
    error,
    isFull,
    draft,
    setDraft,
    send,
    start,
  } = conversation;
  const log = useRef<HTMLDivElement>(null);
  const isLoading = pending !== null;
  const excess = draft.trim().length - MAX_MESSAGE_CHARS;

  // Show a new question at the bottom, and a new reply from its first line.
  // Only the log scrolls; on narrow screens the page position is left alone.
  useEffect(() => {
    const element = log.current;
    if (!element) return;
    const last = element.querySelector<HTMLElement>("article:last-of-type");
    element.scrollTop =
      isLoading || !last ? element.scrollHeight : last.offsetTop - 16;
  }, [messages.length, isLoading]);

  function handleSubmit(event: FormEvent) {
    event.preventDefault();
    send();
  }

  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    // Enter also confirms text from an input method editor; do not send then.
    if (event.key !== "Enter" || event.shiftKey) return;
    if (event.nativeEvent.isComposing) return;
    event.preventDefault();
    send();
  }

  // This view is only shown once a role has been chosen.
  if (jobId === null) return null;

  return (
    <section
      className={styles.panel}
      aria-labelledby="conversation-heading"
    >
      <header className={styles.header}>
        <div>
          <p className={styles.eyebrow}>Career-fit analysis</p>
          <h2
            id="conversation-heading"
            className={styles.heading}
            tabIndex={-1}
          >
            {jobTitle(jobId)}
          </h2>
        </div>
        <button
          type="button"
          className="button"
          onClick={(event) => {
            // A double-click must not request the analysis twice.
            if (event.detail <= 1) start(jobId);
          }}
        >
          Start again
        </button>
      </header>

      <div
        ref={log}
        className={styles.log}
        role="log"
        aria-label="Conversation messages"
        tabIndex={0}
      >
        {messages.map((message, index) => (
          <Message key={index} {...message} />
        ))}
        {hasAnalysis && pending !== null && (
          <Message role="user" content={pending} />
        )}
        {isLoading && (
          <div className={styles.loading}>
            <p role="status">
              {hasAnalysis
                ? "Writing a reply…"
                : "Reading your CV against this role. This can take a moment…"}
            </p>
            {!hasAnalysis && (
              <div className={styles.skeleton} aria-hidden="true">
                <span />
                <span />
                <span />
                <span />
              </div>
            )}
          </div>
        )}
      </div>

      <div className={styles.footer}>
        {error && (
          <div role="alert" className="alert">
            <p>{error}</p>
            {!hasAnalysis && (
              <button
                type="button"
                className="button"
                onClick={() => start(jobId)}
              >
                Retry analysis
              </button>
            )}
          </div>
        )}

        {isFull ? (
          <p role="status" className={styles.limit}>
            This conversation has reached its length limit. Select “Start again”
            to begin a new one.
          </p>
        ) : (
          <form onSubmit={handleSubmit}>
            <label htmlFor="message" className="visually-hidden">
              Your message
            </label>
            <div className={styles.composer}>
              <textarea
                id="message"
                className={styles.input}
                rows={2}
                placeholder="Ask a follow-up question"
                aria-describedby="message-hint"
                value={draft}
                onChange={(event) => setDraft(event.target.value)}
                onKeyDown={handleKeyDown}
                disabled={!hasAnalysis}
                readOnly={isLoading}
              />
              <button
                type="submit"
                className="button button-primary"
                disabled={
                  !hasAnalysis || isLoading || !draft.trim() || excess > 0
                }
              >
                Send
              </button>
            </div>
            <p
              id="message-hint"
              className={excess > 0 ? styles.warning : styles.hint}
            >
              {excess > 0
                ? `Message is ${excess.toLocaleString("en-GB")} characters over the ${MAX_MESSAGE_CHARS.toLocaleString("en-GB")} limit.`
                : "Enter to send, Shift+Enter for a new line."}
            </p>
          </form>
        )}
      </div>
    </section>
  );
}
