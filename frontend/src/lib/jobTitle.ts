/** "job_descriptions/senior_management_accountant_jd" → "Senior Management Accountant" */
export function jobTitle(documentId: string): string {
  const name = documentId.split("/").pop() ?? documentId;
  return name
    .replace(/_jd$/, "")
    .split("_")
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
    .join(" ");
}

/** Position in the shortlist, from a zero-based index: "01". */
export function formatRank(index: number): string {
  return String(index + 1).padStart(2, "0");
}
