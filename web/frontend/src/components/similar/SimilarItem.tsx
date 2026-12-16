import { useLayoutEffect, useRef, useState, type ReactNode } from "react";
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

/** The plot with every shared word wrapped in <mark>, so users see why the movie matched. */
function highlight(text: string, words: string[]): ReactNode {
  if (!words.length) return text;
  const escaped = words.map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const re = new RegExp(`\\b(${escaped.join("|")})\\b`, "gi");
  return text.split(re).map((part, i) => (i % 2 === 1 ? <mark key={i}>{part}</mark> : part));
}

/** One result row: rank, title, similarity bar, shared words; click to expand the full plot. */
export default function SimilarItem({ movie, rank, predictedGenre }: Props) {
  const [open, setOpen] = useState(false);
  const [plot, setPlot] = useState<string | null>(null);
  const [loadingPlot, setLoadingPlot] = useState(false);
  // the plot shows 4 lines; "View more" turns it into a scrollable box
  const [plotOpen, setPlotOpen] = useState(false);
  const [overflows, setOverflows] = useState(false);
  const plotRef = useRef<HTMLParagraphElement>(null);

  useLayoutEffect(() => {
    const el = plotRef.current;
    if (el && !plotOpen) setOverflows(el.scrollHeight > el.clientHeight + 1);
  }, [plot, open, plotOpen]);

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
            {movie.shared_words.length > 0 && (
              <div className="sim-why">
                <span className="sim-section-label">Why it's similar</span>
                <div className="sim-chips">
                  {movie.shared_words.map((w) => (
                    <span key={w} className="sim-chip">
                      {w}
                    </span>
                  ))}
                </div>
              </div>
            )}

            <div>
              <span className="sim-section-label">Plot</span>
              {loadingPlot ? (
                <p className="sim-plot loading">Loading plot…</p>
              ) : (
                <p
                  ref={plotRef}
                  className={`sim-plot ${plotOpen ? "scroll" : "clamped"}`}
                  tabIndex={plotOpen ? 0 : undefined}
                >
                  {highlight(plot ?? "", movie.shared_words)}
                </p>
              )}
            </div>

            {(overflows || movie.wiki_url) && (
              <div className="sim-actions">
                {overflows && (
                  <button type="button" className="sim-action" onClick={() => setPlotOpen(!plotOpen)}>
                    <span className="material-symbols-outlined" aria-hidden="true">
                      {plotOpen ? "unfold_less" : "unfold_more"}
                    </span>
                    {plotOpen ? "View less" : "View more"}
                  </button>
                )}
                {movie.wiki_url && (
                  <a className="sim-action" href={movie.wiki_url} target="_blank" rel="noreferrer">
                    <span className="material-symbols-outlined" aria-hidden="true">
                      open_in_new
                    </span>
                    Wikipedia
                  </a>
                )}
              </div>
            )}
          </div>
        </div>
      )}
    </li>
  );
}
