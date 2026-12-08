import { formatRank, jobTitle } from "@/lib/jobTitle";
import type { CvChunk, Ranking } from "@/types";

import { DocumentViewer } from "./DocumentViewer";
import styles from "./Overview.module.css";
import { ScoreBreakdown } from "./ScoreBreakdown";

export type ShortlistState =
  | { status: "loading" }
  | { status: "error"; message: string }
  | { status: "ready"; rankings: Ranking[]; cvChunks: CvChunk[] };

const STEPS = [
  {
    title: "Compare",
    text: "Your CV is matched against each job description and the roles are ranked by semantic similarity.",
  },
  {
    title: "Analyse",
    text: "Choose a role for a detailed career-fit analysis: strengths, gaps and the evidence behind them.",
  },
  {
    title: "Ask",
    text: "Follow up on anything, from closing a gap to preparing for the interview.",
  },
];

interface Props {
  cvDocumentId: string;
  shortlist: ShortlistState;
  /** The role with a conversation that can be resumed. */
  openedJobId: string | null;
  onSelect: (jobId: string) => void;
  onRetry: () => void;
}

export function Overview({
  cvDocumentId,
  shortlist,
  openedJobId,
  onSelect,
  onRetry,
}: Props) {
  return (
    <main className={styles.overview}>
      <section className={styles.hero} aria-labelledby="intro-heading">
        <div>
          <p className={styles.eyebrow}>From CV to career insight</p>
          <h2 id="intro-heading" className={styles.headline}>
            See where your experience <em>meets the role.</em>
          </h2>
          <p className={styles.lede}>
            An evidence-based reading of your CV against real job descriptions,
            so you know what to lead with and what to work on.
          </p>
          <DocumentViewer
            documentId={cvDocumentId}
            kind="CV"
            fallbackTitle="Your CV"
            label="View CV"
            triggerClassName={`button ${styles.viewCv}`}
          />
        </div>
        <ol className={styles.steps} aria-label="How it works">
          {STEPS.map((step, index) => (
            <li key={step.title}>
              <span className={styles.stepNumber} aria-hidden="true">
                {index + 1}
              </span>
              <div>
                <h3 className={styles.stepTitle}>{step.title}</h3>
                <p className={styles.stepText}>{step.text}</p>
              </div>
            </li>
          ))}
        </ol>
      </section>

      <section aria-labelledby="shortlist-heading">
        <div className={styles.shortlistHeader}>
          <h2 id="shortlist-heading" className={styles.heading} tabIndex={-1}>
            Your shortlist
          </h2>
          <p className={styles.caveat}>
            <strong>A starting point, not a verdict.</strong> Similarity ranking
            is only how roles are first retrieved: it compares the meaning of the
            text. It does not measure how suitable you are, or your chance of
            success.
          </p>
        </div>

        {shortlist.status === "loading" && (
          <>
            <p role="status" className={styles.note}>
              Ranking roles against your CV…
            </p>
            <div className={styles.skeletons} aria-hidden="true">
              <div />
              <div />
              <div />
            </div>
          </>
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
            <ol className={styles.list}>
              {shortlist.rankings.map((ranking, index) => {
                const { document_id, score } = ranking;
                const isOpened = document_id === openedJobId;
                const title = jobTitle(document_id);
                return (
                  <li key={document_id} className={styles.card}>
                    <span className={styles.rank} aria-hidden="true">
                      {formatRank(index)}
                    </span>
                    <div className={styles.role}>
                      <h3 className={styles.title}>
                        <span className="visually-hidden">
                          Rank {index + 1}:{" "}
                        </span>
                        {title}
                      </h3>
                      {isOpened && (
                        <p className={styles.opened}>Conversation in progress</p>
                      )}
                      <DocumentViewer
                        documentId={document_id}
                        kind="Job description"
                        fallbackTitle={title}
                        label="View job description"
                        context={title}
                        triggerClassName="link-button"
                      />
                    </div>
                    <div className={styles.similarity}>
                      <p className={styles.reading}>
                        <span className={styles.similarityLabel}>
                          Similarity score
                        </span>{" "}
                        <span className={styles.score}>{score.toFixed(2)}</span>
                      </p>
                      <ScoreBreakdown
                        ranking={ranking}
                        cvChunks={shortlist.cvChunks}
                      />
                    </div>
                    <button
                      type="button"
                      className={`button button-primary ${styles.action}`}
                      onClick={() => onSelect(document_id)}
                    >
                      {isOpened ? "Resume analysis" : "Analyse fit"}
                      <span className="visually-hidden">: {title}</span>
                    </button>
                  </li>
                );
              })}
            </ol>
            {openedJobId && (
              <p className={styles.note}>
                Analysing a different role replaces your current conversation.
              </p>
            )}
          </>
        )}
      </section>
    </main>
  );
}
