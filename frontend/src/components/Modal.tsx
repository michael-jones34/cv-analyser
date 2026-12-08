import { useId, type ReactNode, type Ref } from "react";

import styles from "./Modal.module.css";

interface Props {
  /** Open it with ref.current.showModal(). */
  ref: Ref<HTMLDialogElement>;
  eyebrow: string;
  title: string;
  children: ReactNode;
}

/**
 * A native modal dialog: it closes on Escape or Close, and the browser returns
 * focus to the control that opened it.
 */
export function Modal({ ref, eyebrow, title, children }: Props) {
  const titleId = useId();
  return (
    <dialog ref={ref} className={styles.dialog} aria-labelledby={titleId}>
      <header className={styles.header}>
        <div>
          <p className={styles.eyebrow}>{eyebrow}</p>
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
        {children}
      </div>
    </dialog>
  );
}
