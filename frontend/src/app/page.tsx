import { CareerAssistant } from "@/components/CareerAssistant";

import styles from "./page.module.css";

export default function Home() {
  return (
    <div className={styles.page}>
      <header className={styles.header}>
        <h1 className={styles.title}>Career Intelligence Assistant</h1>
        <p className={styles.subtitle}>CV: Daniel Mercer</p>
      </header>
      <CareerAssistant />
    </div>
  );
}
