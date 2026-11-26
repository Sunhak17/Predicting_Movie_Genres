import { useEffect, useState } from "react";
import { findSimilar, type MovieSummary, type SimilarResponse } from "../../api";
import Eyebrow from "../ui/Eyebrow";
import NotLoaded from "../ui/NotLoaded";
import SimilarItem from "./SimilarItem";

interface Props {
  /** the plot that was analyzed (not the live textarea text) */
  plot: string;
  predictedGenre: string | null;
  enabled: boolean;
}

const TOP_K = 5;

/** Task 3: similar-movie finder (cosine similarity on TF-IDF). */
export default function SimilarCard({ plot, predictedGenre, enabled }: Props) {
  const [source, setSource] = useState<MovieSummary | null>(null); // null = search from the plot
  const [data, setData] = useState<SimilarResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!enabled) return;
    let cancelled = false;
    setLoading(true);
    setError(null);
    findSimilar({ ...(source ? { movie_id: source.id } : { plot }), k: TOP_K })
      .then((res) => !cancelled && setData(res))
      .catch((e) => !cancelled && setError((e as Error).message))
      .finally(() => !cancelled && setLoading(false));
    return () => {
      cancelled = true;
    };
  }, [enabled, plot, source]);

  if (!enabled) {
    return (
      <section className="card span-2">
        <Eyebrow n={3} name="Similar movies" />
        <NotLoaded notebook="09_similar_movies" />
      </section>
    );
  }

  const results = data?.results ?? [];

  return (
    <section className="card span-2 similar-card">
      <div className="card-row">
        <Eyebrow n={3} name="Similar movies" />
        <span className="muted small">cosine similarity on TF-IDF</span>
      </div>

      <div className="source-row">
        {source ? (
          <span className="source">
            Movies like <strong>{source.title}</strong> ({source.year})
            <button className="link-btn" onClick={() => setSource(null)}>
              ← back to your plot
            </button>
          </span>
        ) : (
          <span className="source">
            Movies like <strong>your plot</strong>
          </span>
        )}
      </div>

      {error && <p className="error">{error}</p>}

      {loading && results.length === 0 ? (
        <p className="muted small">Searching…</p>
      ) : results.length === 0 && !error ? (
        <p className="muted small">No similar movies found.</p>
      ) : (
        <ol className={`similar ${loading ? "is-loading" : ""}`}>
          {results.map((m, i) => (
            <SimilarItem
              key={m.id}
              movie={m}
              rank={i + 1}
              predictedGenre={source ? source.genre : predictedGenre}
              onMoreLikeThis={(mv) => setSource(mv)}
            />
          ))}
        </ol>
      )}
    </section>
  );
}
