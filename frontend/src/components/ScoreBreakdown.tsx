import { useId, useRef } from "react";

import { jobTitle } from "@/lib/jobTitle";
import type { BreakdownEntry, CvChunk, Ranking } from "@/types";

import styles from "./ScoreBreakdown.module.css";

// Rounding happens here only; the API sends unrounded values.
const format = (value: number) => value.toFixed(4);

/** "Daniel Mercer > Key Skills" → "Key Skills": drops the document's title. */
function heading(section: string): string {
  const [title, ...rest] = section.split(" > ");
  return rest.join(" > ") || title || "Untitled section";
}

function Passage({ label, section, text }: Record<string, string>) {
  return (
    <div className={styles.passage}>
      <h3 className={styles.passageLabel}>{label}</h3>
      {section && <p className={styles.hierarchy}>{section}</p>}
      <p className={styles.text}>{text}</p>
    </div>
  );
}

function ChunkRow({ chunk, entry }: { chunk: CvChunk; entry: BreakdownEntry }) {
  const { match, contribution } = entry;
  return (
    <li>
      <details className={match ? styles.row : styles.unmatchedRow}>
        <summary className={styles.summary}>
          <span className={styles.index}>{chunk.chunk_index + 1}</span>
          <span className={styles.cvHeading}>{heading(chunk.section)}</span>
          <span className={styles.jdHeading}>
            <span aria-hidden="true">→ </span>
            {match ? heading(match.section) : "No match retrieved"}
          </span>
          <span className={styles.value}>
            <span className="visually-hidden">Contribution </span>
            {format(contribution)}
          </span>
        </summary>

        <div className={styles.detail}>
          {match ? (
            <>
              <p className={styles.figures}>
                Similarity {format(match.similarity)} · Cosine distance{" "}
                {format(match.distance)} · Contribution {format(contribution)}
              </p>
              <div className={styles.pair}>
                <Passage
                  label="Your CV"
                  section={chunk.section}
                  text={chunk.text}
                />
                <Passage
                  label="Job description"
                  section={match.section}
                  text={match.text}
                />
              </div>
            </>
          ) : (
            <>
              <p className={styles.figures}>
                Contribution {format(contribution)}
              </p>
              <p className={styles.noMatch}>
                No match for this CV section was retrieved within the five
                closest job description chunks across all job descriptions
                combined. This does not mean that the job description contains
                nothing relevant to this experience.
              </p>
              <Passage
                label="Your CV"
                section={chunk.section}
                text={chunk.text}
              />
            </>
          )}
        </div>
      </details>
    </li>
  );
}

interface Props {
  ranking: Ranking;
  cvChunks: CvChunk[];
}

export function ScoreBreakdown({ ranking, cvChunks }: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  const title = jobTitle(ranking.document_id);

  const entries = new Map(
    ranking.breakdown.map((entry) => [entry.cv_chunk_id, entry]),
  );
  const sum = ranking.breakdown.reduce(
    (total, entry) => total + entry.contribution,
    0,
  );
  const matched = ranking.breakdown.filter((entry) => entry.match).length;

  return (
    <>
      <button
        type="button"
        className={styles.trigger}
        aria-haspopup="dialog"
        onClick={() => dialog.current?.showModal()}
      >
        How this score was calculated
        <span className="visually-hidden">: {title}</span>
      </button>

      {/* A modal dialog closes on Escape and returns focus to the button. */}
      <dialog ref={dialog} className={styles.dialog} aria-labelledby={titleId}>
        <header className={styles.header}>
          <div>
            <p className={styles.eyebrow}>How this score was calculated</p>
            <h2 id={titleId} className={styles.title}>
              {title}
            </h2>
          </div>
          <form method="dialog">
            <button className="button">Close</button>
          </form>
        </header>

        {/* Focusable so that it can be scrolled from the keyboard. */}
        <div className={styles.body} tabIndex={0}>
          <p className={styles.calculation}>
            {format(sum)} <span>sum of contributions</span> ÷ {cvChunks.length}{" "}
            <span>CV chunks</span> = <strong>{format(ranking.score)}</strong>{" "}
            <span>similarity score</span>
          </p>
          <p className={styles.counts}>
            {matched} matched · {cvChunks.length - matched} with no match
            retrieved
          </p>
          {/* The limit of five is n_jd_results in backend shortlisting.py. */}
          <p className={styles.method}>
            For each CV chunk, the five closest job description chunks are
            retrieved across all jobs combined, not five per job. The closest of
            those from this job counts, as 1 minus its cosine distance (never
            below zero); a chunk with none counts as zero. This is textual
            similarity, not a percentage or a probability of suitability. Values
            are rounded to four decimal places.
          </p>

          <p className={styles.columns} aria-hidden="true">
            <span>CV section → closest section of this job</span>
            <span>Contribution</span>
          </p>
          <ol className={styles.list}>
            {cvChunks.map((chunk) => {
              const entry = entries.get(chunk.chunk_id);
              return (
                entry && (
                  <ChunkRow key={chunk.chunk_id} chunk={chunk} entry={entry} />
                )
              );
            })}
          </ol>
        </div>
      </dialog>
    </>
  );
}
