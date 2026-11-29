/** 0.812 -> "81%" */
export const pct0 = (v: number) => `${Math.round(v * 100)}%`;

/** "South_Korean" -> "South Korean" */
export const nice = (s: string) => s.replace(/_/g, " ");
