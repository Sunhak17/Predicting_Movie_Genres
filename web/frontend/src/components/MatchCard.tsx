import { useEffect, useState } from "react";
import { matchMovie, type MatchResponse } from "../api";
import { nice } from "../utils/format";
import Poster from "./similar/Poster";

interface Props {
  /** the plot that was analyzed */
  plot: string;
}

const HEADINGS = {
  confident: "This is probably",
  possible: "Is it one of these?",
} as const;

/** Shown above the tasks: which movie is the user describing? (notebook 10: hybrid search) */
export default function MatchCard({ plot }: Props) {
  const [data, setData] = useState<MatchResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [selected, setSelected] = useState(0);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setSelected(0);
    matchMovie(plot)
      .then((res) => !cancelled && setData(res))
      .catch(() => !cancelled && setData(null))
      .finally(() => !cancelled && setLoading(false));
    return () => {
      cancelled = true;
    };
  }, [plot]);

  if (loading) {
    return (
      <section className="card span-2 match-card">
        <p className="muted small">Looking for this movie…</p>
      </section>
    );
  }

  // backend error (e.g. no index loaded): hide the card, the tasks below still work
  if (!data) return null;

  if (data.status === "not_found" || data.candidates.length === 0) {
    return (
      <section className="card span-2 match-card not-found">
        <span className="match-icon" aria-hidden>
          🔍
        </span>
        <div>
          <strong>Movie not found</strong>
          <p className="muted small">
            No movie in the dataset is close enough to this plot. Try adding details you remember (a scene, a place,
            a character name). The predictions below are based on the plot alone.
          </p>
        </div>
      </section>
    );
  }

  const m = data.candidates[Math.min(selected, data.candidates.length - 1)];
  const others = data.candidates.map((c, i) => ({ c, i })).filter(({ i }) => i !== selected);

  return (
    <section className={`card span-2 match-card ${data.status}`}>
      <div className="match-main">
        <Poster wikiUrl={m.wiki_url} title={m.title} size="large" />
        <div className="match-body">
          <p className="eyebrow">{selected === 0 ? HEADINGS[data.status] : "You picked"}</p>
          <h2 className="match-title">
            {m.title} <span className="muted">({m.year})</span>
          </h2>
          <div className="sim-meta">
            <span>{nice(m.origin)}</span>
            {m.genre && <span className="tag cap">{m.genre}</span>}
            <span className="tag match">match score {m.score.toFixed(2)}</span>
          </div>
          <dl className="match-facts">
            {m.director && (
              <div>
                <dt>Director</dt>
                <dd>{m.director}</dd>
              </div>
            )}
            {m.cast && (
              <div>
                <dt>Cast</dt>
                <dd>{m.cast}</dd>
              </div>
            )}
          </dl>
          <p className="match-snippet">{m.snippet}…</p>
          {m.wiki_url && (
            <a className="link-btn" href={m.wiki_url} target="_blank" rel="noreferrer">
              Open on Wikipedia ↗
            </a>
          )}
        </div>
      </div>

      {others.length > 0 && (
        <div className="match-others">
          <p className="muted small">{data.status === "confident" ? "Not it? Other candidates:" : "Other candidates:"}</p>
          <ul>
            {others.map(({ c, i }) => (
              <li key={`${c.title}-${c.year}`}>
                <button onClick={() => setSelected(i)} title={c.snippet}>
                  <Poster wikiUrl={c.wiki_url} title={c.title} size="medium" />
                  <span className="other-title">{c.title}</span>
                  <span className="muted small">{c.year}</span>
                </button>
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  );
}
