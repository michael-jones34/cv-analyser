import { useRef, useState } from "react";
import Markdown, { type Components } from "react-markdown";

import { fetchDocument } from "@/lib/api";
import type { SourceDocument } from "@/types";

import styles from "./DocumentViewer.module.css";
import { Modal } from "./Modal";

// Keep the document's headings, in order, below the dialog's own h2.
const MARKDOWN_COMPONENTS: Components = { h1: "h3", h2: "h4", h3: "h5" };

type State =
  | { status: "idle" }
  | { status: "loading" }
  | { status: "error"; message: string }
  | { status: "ready"; document: SourceDocument };

interface Props {
  documentId: string;
  kind: "CV" | "Job description";
  /** Shown until the document's own title arrives. */
  fallbackTitle: string;
  label: string;
  /** Distinguishes repeated labels for screen readers. */
  context?: string;
  triggerClassName: string;
}

/** A button that opens one original source document in a dialog. */
export function DocumentViewer({
  documentId,
  kind,
  fallbackTitle,
  label,
  context,
  triggerClassName,
}: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [state, setState] = useState<State>({ status: "idle" });

  function load() {
    setState({ status: "loading" });
    fetchDocument(documentId).then(
      (document) => setState({ status: "ready", document }),
      (error: Error) =>
        setState({ status: "error", message: error.message }),
    );
  }

  // Fetched on first opening, then reused; a failed request is tried again.
  function open() {
    dialog.current?.showModal();
    if (state.status === "idle" || state.status === "error") load();
  }

  return (
    <>
      <button
        type="button"
        className={triggerClassName}
        aria-haspopup="dialog"
        onClick={open}
      >
        {label}
        {context && <span className="visually-hidden">: {context}</span>}
      </button>

      <Modal
        ref={dialog}
        eyebrow={kind}
        title={state.status === "ready" ? state.document.title : fallbackTitle}
      >
        {state.status === "loading" && (
          <p role="status" className={styles.loading}>
            Loading document…
          </p>
        )}
        {state.status === "error" && (
          <div role="alert" className="alert">
            <p>{state.message}</p>
            <button type="button" className="button" onClick={load}>
              Retry
            </button>
          </div>
        )}
        {state.status === "ready" && (
          <article className={styles.document}>
            {/* Raw HTML is not rendered, and images are not loaded. */}
            <Markdown
              components={MARKDOWN_COMPONENTS}
              disallowedElements={["img"]}
            >
              {state.document.content}
            </Markdown>
          </article>
        )}
      </Modal>
    </>
  );
}
