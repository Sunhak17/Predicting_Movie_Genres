import { useState } from "react";
import { getMovie, type SimilarMovie } from "../../api";
import { nice } from "../../utils/format";
import Poster from "./Poster";

interface Props {
  movie: SimilarMovie;
  rank: number;
  /** highlight the genre chip when it matches the predicted genre */
  predictedGenre: string | null;
  onMoreLikeThis: (movie: SimilarMovie) => void;
}

/** One result row: rank, title, similarity bar, shared words; click to expand the full plot. */
export default function SimilarItem({ movie, rank, predictedGenre, onMoreLikeThis }: Props) {
  const [open, setOpen] = useState(false);
  const [plot, setPlot] = useState<string | null>(null);
  const [loadingPlot, setLoadingPlot] = useState(false);

  async function toggle() {
    const next = !open;
    setOpen(next);
    if (next && plot == null) {
      setLoadingPlot(true);
      try {
        setPlot((await getMovie(movie.id)).plot);
      } catch {
        setPlot(movie.snippet + "…");
      } finally {
        setLoadingPlot(false);
      }
    }
  }

  const sameGenre = predictedGenre != null && movie.genre === predictedGenre;

  return (
    <li className={`sim-item ${open ? "open" : ""}`}>
      <button className="sim-row" onClick={toggle} aria-expanded={open}>
        <span className="rank">{rank}</span>
        <Poster movieId={movie.id} title={movie.title} />
        <span className="sim-main">
          <strong>{movie.title}</strong>
          <span className="sim-meta">
            <span>{movie.year}</span>
            <span>{nice(movie.origin)}</span>
            <span className={`tag cap ${sameGenre ? "match" : ""}`}>{movie.genre}</span>
          </span>
          {movie.shared_words.length > 0 && (
            <span className="shared">
              <span className="muted">Shared words:</span>
              {movie.shared_words.map((w) => (
                <span key={w} className="word">
                  {w}
                </span>
              ))}
            </span>
          )}
        </span>
        <span className="sim-score">
          <strong>{movie.similarity.toFixed(2)}</strong>
          <span className="sim-bar">
            <span style={{ width: `${Math.min(100, movie.similarity * 100)}%` }} />
          </span>
        </span>
        <span className="chevron" aria-hidden>
          ▾
        </span>
      </button>

      {open && (
        <div className="sim-detail">
          <Poster movieId={movie.id} title={movie.title} size="large" />
          <div className="sim-detail-body">
            <p className="sim-plot">{loadingPlot ? "Loading plot…" : plot}</p>
            <div className="sim-actions">
              <button className="btn secondary small-btn" onClick={() => onMoreLikeThis(movie)}>
                More like this →
              </button>
              {movie.wiki_url && (
                <a className="link-btn" href={movie.wiki_url} target="_blank" rel="noreferrer">
                  Open on Wikipedia ↗
                </a>
              )}
            </div>
          </div>
        </div>
      )}
    </li>
  );
}
