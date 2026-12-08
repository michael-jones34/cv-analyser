"use client";

import { useEffect, useRef, useState } from "react";

import { fetchShortlist } from "@/lib/api";

import styles from "./CareerAssistant.module.css";
import { ConversationPanel } from "./ConversationPanel";
import { JobRail } from "./JobRail";
import { Overview, type ShortlistState } from "./Overview";
import { useConversation } from "./useConversation";

const CV_DOCUMENT_ID = "cvs/daniel_mercer_cv";

export function CareerAssistant() {
  const [shortlist, setShortlist] = useState<ShortlistState>({
    status: "loading",
  });
  const [attempt, setAttempt] = useState(0);
  const [view, setView] = useState<"overview" | "analysis">("overview");
  const hasNavigated = useRef(false);
  const conversation = useConversation(CV_DOCUMENT_ID);

  // The role whose analysis exists or is on its way. Opening it again must not
  // request another one.
  const openedJobId =
    conversation.hasAnalysis || conversation.pending !== null
      ? conversation.jobId
      : null;

  useEffect(() => {
    const controller = new AbortController();
    fetchShortlist({ cv_document_id: CV_DOCUMENT_ID }, controller.signal).then(
      ({ rankings, cv_chunks: cvChunks }) => {
        if (controller.signal.aborted) return;
        setShortlist({ status: "ready", rankings, cvChunks });
      },
      (error: Error) => {
        if (controller.signal.aborted) return;
        setShortlist({ status: "error", message: error.message });
      },
    );
    return () => controller.abort();
  }, [attempt]);

  // Move focus with the view, so keyboard and screen reader users are not left
  // on a control that has disappeared.
  useEffect(() => {
    if (!hasNavigated.current) return;
    const id = view === "analysis" ? "conversation-heading" : "shortlist-heading";
    document.getElementById(id)?.focus();
  }, [view]);

  function reload() {
    setShortlist({ status: "loading" });
    setAttempt((value) => value + 1);
  }

  // Called only from click handlers: this is the sole way an analysis begins.
  function openJob(jobId: string) {
    if (jobId !== openedJobId) conversation.start(jobId);
    hasNavigated.current = true;
    setView("analysis");
  }

  if (view === "analysis" && shortlist.status === "ready") {
    return (
      <main className={styles.workspace} data-view="analysis">
        <JobRail
          rankings={shortlist.rankings}
          selectedJobId={conversation.jobId}
          onSelect={openJob}
          onBack={() => setView("overview")}
        />
        <ConversationPanel conversation={conversation} />
      </main>
    );
  }

  return (
    <Overview
      cvDocumentId={CV_DOCUMENT_ID}
      shortlist={shortlist}
      openedJobId={openedJobId}
      onSelect={openJob}
      onRetry={reload}
    />
  );
}
