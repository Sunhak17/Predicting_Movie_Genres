import { pct0 } from "../../utils/format";

interface Props {
  value: string;
  confidence: number;
  /** true/false when the true answer is known (random test movie), otherwise null */
  ok: boolean | null;
}

/** Big predicted value + "81% confidence" + optional ✓/✗ badge. */
export default function Verdict({ value, confidence, ok }: Props) {
  return (
    <div className="verdict">
      <span className="verdict-value cap">{value}</span>
      <span className="confidence">{pct0(confidence)} confidence</span>
      {ok != null && <span className={`badge ${ok ? "ok" : "bad"}`}>{ok ? "✓ Correct" : "✗ Wrong"}</span>}
    </div>
  );
}
