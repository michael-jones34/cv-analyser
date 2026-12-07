"use client";

import { useEffect, useState } from "react";

import { fetchShortlist } from "@/lib/api";

import styles from "./CareerAssistant.module.css";
import { ConversationPanel } from "./ConversationPanel";
import { JobShortlist, type ShortlistState } from "./JobShortlist";
import { useConversation } from "./useConversation";

const CV_DOCUMENT_ID = "cvs/daniel_mercer_cv";

export function CareerAssistant() {
  const [shortlist, setShortlist] = useState<ShortlistState>({
    status: "loading",
  });
  const [attempt, setAttempt] = useState(0);
  const conversation = useConversation(CV_DOCUMENT_ID);
  const { start } = conversation;

  // The opening analysis is started from this callback, not from its own
  // effect: React runs effects twice in development, and the aborted first run
  // never reaches start(), so only one model call is made.
  useEffect(() => {
    const controller = new AbortController();
    fetchShortlist({ cv_document_id: CV_DOCUMENT_ID }, controller.signal).then(
      ({ rankings }) => {
        if (controller.signal.aborted) return;
        setShortlist({ status: "ready", rankings });
        if (rankings.length > 0) start(rankings[0].document_id);
      },
      (error: Error) => {
        if (controller.signal.aborted) return;
        setShortlist({ status: "error", message: error.message });
      },
    );
    return () => controller.abort();
  }, [attempt, start]);

  function reload() {
    setShortlist({ status: "loading" });
    setAttempt((value) => value + 1);
  }

  return (
    <main className={styles.layout}>
      <JobShortlist
        shortlist={shortlist}
        selectedJobId={conversation.jobId}
        onSelect={(jobId) => {
          if (jobId !== conversation.jobId) start(jobId);
        }}
        onRetry={reload}
      />
      <ConversationPanel conversation={conversation} />
    </main>
  );
}
