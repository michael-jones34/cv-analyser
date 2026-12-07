import { CareerAssistant } from "@/components/CareerAssistant";

import styles from "./page.module.css";

export default function Home() {
  return (
    <div className={styles.page}>
      <header className={styles.masthead}>
        <h1 className={styles.brand}>
          Career Intelligence <em>Assistant</em>
        </h1>
        <p className={styles.candidate}>
          CV <strong>Daniel Mercer</strong>
        </p>
      </header>
      <CareerAssistant />
    </div>
  );
}
