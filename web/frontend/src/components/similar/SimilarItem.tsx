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
export default function SimilarItem({ movie, rank, predictedGenre }: Props) {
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
      <button type="button" className="sim-row" onClick={toggle} aria-expanded={open}>
        <span className="rank">{rank}</span>
        <Poster movieId={movie.id} title={movie.title} />
        <span className="sim-main">
          <span className="sim-title-line">
            <strong>
              {movie.title} ({movie.year})
            </strong>
            <span className="sim-meta">
              <span>· {nice(movie.origin)}</span>
              <span className={`tag cap ${sameGenre ? "match" : ""}`}>{movie.genre}</span>
            </span>
          </span>
          {movie.shared_words.length > 0 && (
            <span className="shared">
              <span className="shared-label">Shared attributes:</span>
              <span className="shared-words-list">{movie.shared_words.join(", ")}</span>
            </span>
          )}
        </span>
        <span className="sim-score">
          <span className="sim-bar">
            <span style={{ width: `${Math.min(100, movie.similarity * 100)}%` }} />
          </span>
          <strong>{movie.similarity.toFixed(2)}</strong>
        </span>
        <span className="chevron material-symbols-outlined" aria-hidden="true">
          arrow_drop_down
        </span>
      </button>

      {open && (
        <div className="sim-detail">
          <Poster movieId={movie.id} title={movie.title} size="large" />
          <div className="sim-detail-body">
            <p className="sim-plot">{loadingPlot ? "Loading plot…" : plot}</p>
            {movie.wiki_url && (
              <div className="sim-actions">
                <a className="link-btn" href={movie.wiki_url} target="_blank" rel="noreferrer">
                  Open on Wikipedia ↗
                </a>
              </div>
            )}
          </div>
        </div>
      )}
    </li>
  );
}
