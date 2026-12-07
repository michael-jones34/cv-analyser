import { useEffect, useRef } from "react";

import { formatRank, jobTitle } from "@/lib/jobTitle";
import type { Ranking } from "@/types";

import styles from "./JobRail.module.css";

interface Props {
  rankings: Ranking[];
  selectedJobId: string | null;
  onSelect: (jobId: string) => void;
  onBack: () => void;
}

export function JobRail({ rankings, selectedJobId, onSelect, onBack }: Props) {
  const list = useRef<HTMLOListElement>(null);

  // On narrow screens the roles scroll sideways; keep the selected one visible,
  // both when the selection changes and when a resize or rotation reflows them.
  useEffect(() => {
    const element = list.current;
    if (!element) return;
    // The observer also reports once as soon as it starts watching.
    const observer = new ResizeObserver(() => {
      element
        .querySelector('[aria-current="true"]')
        ?.scrollIntoView({ block: "nearest", inline: "nearest" });
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, [selectedJobId]);

  return (
    <nav className={styles.rail} aria-label="Job shortlist">
      <button type="button" className={styles.back} onClick={onBack}>
        <span aria-hidden="true">← </span>Back to shortlist
      </button>
      <p className={styles.note}>
        Ordered by similarity, not suitability. Choosing another role starts a
        new analysis and clears this conversation.
      </p>
      <ol ref={list} className={styles.list}>
        {rankings.map(({ document_id, score }, index) => (
          <li key={document_id}>
            <button
              type="button"
              className={styles.job}
              aria-current={document_id === selectedJobId ? "true" : undefined}
              onClick={(event) => {
                // The second click of a double-click on the previous view can
                // land here; it must not start another analysis.
                if (event.detail <= 1) onSelect(document_id);
              }}
            >
              <span className={styles.rank}>{formatRank(index)}</span>
              <span>
                <span className={styles.title}>{jobTitle(document_id)}</span>
                <span className={styles.score}>
                  Similarity {score.toFixed(2)}
                </span>
              </span>
            </button>
          </li>
        ))}
      </ol>
    </nav>
  );
}
