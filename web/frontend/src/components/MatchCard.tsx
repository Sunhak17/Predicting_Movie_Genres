import { useEffect, useState } from "react";
import { getMovie, type MatchMovie } from "../api";
import { nice } from "../utils/format";
import Poster from "./similar/Poster";

interface Props {
  movie: MatchMovie;
}

/** The dataset movie the analyzed plot describes (its own plot, or a summary of it). */
export default function MatchCard({ movie }: Props) {
  const [plot, setPlot] = useState<string | null>(null);
  const [expanded, setExpanded] = useState(false);

  useEffect(() => {
    let cancelled = false;
    setPlot(null);
    setExpanded(false);
    getMovie(movie.id)
      .then((m) => !cancelled && setPlot(m.plot))
      .catch(() => !cancelled && setPlot(null));
    return () => {
      cancelled = true;
    };
  }, [movie.id]);

  return (
    <section className="card span-2 match-card">
      <article className="top-match">
        <Poster movieId={movie.id} title={movie.title} size="large" />
        <div className="top-match-body">
          <span className={`top-match-label ${movie.exact ? "exact" : ""}`}>
            <span className="material-symbols-outlined" aria-hidden="true">
              {movie.exact ? "verified" : "movie"}
            </span>
            {movie.exact ? "Exact match" : "Likely match"}
          </span>
          <h4 className="top-match-title">
            {movie.title} <span className="top-match-year">({movie.year})</span>
          </h4>
          <span className="sim-meta">
            <span>{nice(movie.origin)}</span>
            <span className="tag cap">{movie.genre}</span>
          </span>
          {plot && <p className={`top-match-plot ${expanded ? "expanded" : ""}`}>{plot}</p>}
          <div className="sim-actions">
            {plot && plot.length > 280 && (
              <button type="button" className="link-btn" onClick={() => setExpanded(!expanded)}>
                {expanded ? "Show less" : "Read full plot"}
              </button>
            )}
            {movie.wiki_url && (
              <a className="link-btn" href={movie.wiki_url} target="_blank" rel="noreferrer">
                Open on Wikipedia ↗
              </a>
            )}
          </div>
        </div>
        <div className="top-match-score">
          <strong>{movie.similarity.toFixed(2)}</strong>
          <span className="sim-bar">
            <span style={{ width: `${Math.min(100, movie.similarity * 100)}%` }} />
          </span>
          <span className="muted small">similarity</span>
        </div>
      </article>
    </section>
  );
}

/** Shown when the analyzed plot does not point to any movie in the dataset. */
export function NoMatchCard() {
  return (
    <section className="card span-2 no-match-card" role="status">
      <span className="no-match-icon material-symbols-outlined" aria-hidden="true">
        search
      </span>
      <div className="no-match-body">
        <h4>Movie not found</h4>
        <p>
          No movie in the dataset is close enough to this plot. Try adding details you remember (a scene, a place, a
          character name). The predictions below are based on the plot alone.
        </p>
      </div>
    </section>
  );
}
