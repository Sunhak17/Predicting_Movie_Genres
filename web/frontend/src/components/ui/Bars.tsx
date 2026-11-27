import { pct0 } from "../../utils/format";

interface Props {
  items: { label: string; value: number }[];
}

/** Horizontal score bars; the first (highest) item is highlighted. */
export default function Bars({ items }: Props) {
  return (
    <ul className="bars">
      {items.map((it, i) => (
        <li key={it.label}>
          <span className={`bar-label cap ${i === 0 ? "top-label" : ""}`}>{it.label}</span>
          <span className="bar-track">
            <span className={`bar-fill ${i === 0 ? "top" : ""}`} style={{ width: `${it.value * 100}%` }} />
          </span>
          <span className="bar-value">{pct0(it.value)}</span>
        </li>
      ))}
    </ul>
  );
}
