import { jobTitle } from "@/lib/jobTitle";
import type { Ranking } from "@/types";

import styles from "./JobShortlist.module.css";

export type ShortlistState =
  | { status: "loading" }
  | { status: "error"; message: string }
  | { status: "ready"; rankings: Ranking[] };

interface Props {
  shortlist: ShortlistState;
  selectedJobId: string | null;
  onSelect: (jobId: string) => void;
  onRetry: () => void;
}

export function JobShortlist({
  shortlist,
  selectedJobId,
  onSelect,
  onRetry,
}: Props) {
  return (
    <section className="panel" aria-labelledby="shortlist-heading">
      <div className={styles.body}>
        <h2 id="shortlist-heading" className={styles.heading}>
          Job shortlist
        </h2>

        {shortlist.status === "loading" && (
          <p role="status" className={styles.note}>
            Ranking jobs against the CV…
          </p>
        )}

        {shortlist.status === "error" && (
          <div role="alert" className="alert">
            <p>{shortlist.message}</p>
            <button type="button" className="button" onClick={onRetry}>
              Retry
            </button>
          </div>
        )}

        {shortlist.status === "ready" && shortlist.rankings.length === 0 && (
          <div role="status" className={styles.note}>
            <p>
              No matching jobs were returned. Check that job descriptions have
              been added and restart the backend to index them.
            </p>
            <button type="button" className="button" onClick={onRetry}>
              Check again
            </button>
          </div>
        )}

        {shortlist.status === "ready" && shortlist.rankings.length > 0 && (
          <>
            <p className={styles.note}>
              Ordered by similarity score, which measures how alike the text of
              the CV and job description is. It does not measure how suitable a
              candidate is.
            </p>
            <ol className={styles.list}>
              {shortlist.rankings.map(({ document_id, score }) => (
                <li key={document_id}>
                  <button
                    type="button"
                    className={styles.job}
                    aria-current={
                      document_id === selectedJobId ? "true" : undefined
                    }
                    onClick={() => onSelect(document_id)}
                  >
                    <span className={styles.title}>{jobTitle(document_id)}</span>
                    <span className={styles.score}>
                      Similarity score {score.toFixed(2)}
                    </span>
                  </button>
                </li>
              ))}
            </ol>
          </>
        )}
      </div>
    </section>
  );
}
