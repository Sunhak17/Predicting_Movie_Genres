import { useEffect, useState } from "react";
import { matchMovie, type MatchResponse } from "../api";
import { nice } from "../utils/format";
import Poster from "./similar/Poster";

interface Props {
  /** the plot that was analyzed */
  plot: string;
}

const HEADINGS = {
  confident: "Movie Identified:",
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
        <div className="match-tile" aria-hidden="true">
          <span className="material-symbols-outlined match-tile-icon">search</span>
        </div>
        <div>
          <strong className="not-found-title">Movie not found</strong>
          <p className="muted small">
            No movie in the dataset is close enough to this plot. Try adding details you remember (a scene, a place,
            a character name). The predictions below are based on the plot alone.
          </p>
        </div>
      </section>
    );
  }

  const activeIdx = Math.min(selected, data.candidates.length - 1);
  const m = data.candidates[activeIdx];
  const others = data.candidates.map((c, i) => ({ c, i })).filter(({ i }) => i !== activeIdx);

  return (
    <section className={`card span-2 match-card ${data.status}`}>
      <div className="match-main">
        <div className="match-poster-badge">
          <Poster wikiUrl={m.wiki_url} title={m.title} size="large" />
          {data.status === "confident" && (
            <span className="verified-badge" aria-hidden="true">
              <span className="material-symbols-outlined">verified</span>
            </span>
          )}
        </div>

        <div className="match-body">
          <div className="match-header-row">
            <h2 className="match-title">
              <span className="match-prefix">{activeIdx === 0 ? HEADINGS[data.status] : "You picked:"}</span>{" "}
              <strong className="match-highlight">
                {m.title} ({m.year})
              </strong>
            </h2>
          </div>

          <p className="match-snippet">{m.snippet}…</p>

          <div className="sim-meta">
            <span>{nice(m.origin)}</span>
            {m.genre && <span className="tag cap">{m.genre}</span>}
            <span className="tag match">match score {m.score.toFixed(2)}</span>
            {m.wiki_url && (
              <a className="link-btn" href={m.wiki_url} target="_blank" rel="noreferrer">
                Open on Wikipedia ↗
              </a>
            )}
          </div>

          {(m.director || m.cast) && (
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
          )}
        </div>
      </div>

      {others.length > 0 && (
        <div className="match-others">
          <p className="muted small">
            {data.status === "confident" ? "Not it? Other candidates:" : "Other candidates:"}
          </p>
          <ul>
            {others.map(({ c, i }) => (
              <li key={`${c.title}-${c.year}-${i}`}>
                <button type="button" onClick={() => setSelected(i)} title={c.snippet}>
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
