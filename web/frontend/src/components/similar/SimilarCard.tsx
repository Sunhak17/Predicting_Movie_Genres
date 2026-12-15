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
  /** movie already shown in the match card: left out of the list */
  matchId?: number | null;
}

const TOP_K = 5;
const MAX_K = 50;

/** Task 3: similar-movie finder (cosine similarity on TF-IDF). */
export default function SimilarCard({ plot, predictedGenre, enabled, matchId = null }: Props) {
  const [source, setSource] = useState<MovieSummary | null>(null); // null = search from the plot
  const [fetchedK, setFetchedK] = useState(TOP_K);
  const [visibleCount, setVisibleCount] = useState(TOP_K);
  const [data, setData] = useState<SimilarResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!enabled) return;
    let cancelled = false;
    setLoading(true);
    setError(null);
    // one extra result in case the matched movie is among them
    const k = Math.min(MAX_K, fetchedK + (matchId != null ? 1 : 0));
    findSimilar({ ...(source ? { movie_id: source.id } : { plot }), k })
      .then((res) => !cancelled && setData(res))
      .catch((e) => !cancelled && setError((e as Error).message))
      .finally(() => !cancelled && setLoading(false));
    return () => {
      cancelled = true;
    };
  }, [enabled, plot, source, fetchedK, matchId]);

  if (!enabled) {
    return (
      <section className="card span-2 similar-card">
        <div className="card-row eyebrow-divider">
          <Eyebrow n={3} name="Similar movies" />
        </div>
        <NotLoaded notebook="05_model_training" />
      </section>
    );
  }

  const allResults = (data?.results ?? []).filter((m) => m.id !== matchId).slice(0, fetchedK);
  const results = allResults.slice(0, visibleCount);
  const hasMoreInCache = visibleCount < allResults.length;
  const canFetchMore = allResults.length >= fetchedK && fetchedK < MAX_K;
  const canExploreMore = allResults.length > 0 && (loading || hasMoreInCache || canFetchMore);
  const canExploreLess = visibleCount > TOP_K && allResults.length > TOP_K;

  function handleExploreMore() {
    const next = Math.min(MAX_K, visibleCount + TOP_K);
    setVisibleCount(next);
    if (next > fetchedK) {
      setFetchedK(next);
    }
  }

  function handleExploreLess() {
    const currentShown = Math.min(visibleCount, allResults.length);
    setVisibleCount(Math.max(TOP_K, currentShown - TOP_K));
  }

  function resetPagination() {
    setFetchedK(TOP_K);
    setVisibleCount(TOP_K);
  }

  return (
    <section className="card span-2 similar-card">
      <div className="card-row eyebrow-divider">
        <Eyebrow n={3} name="Similar movies" />
      </div>

      <div className="source-row">
        {source ? (
          <h4 className="source">
            Companion titles similar to <strong className="accent-purple">{source.title}</strong> ({source.year})
            <button
              type="button"
              className="link-btn"
              onClick={() => {
                setSource(null);
                resetPagination();
              }}
            >
              ← back to your plot
            </button>
          </h4>
        ) : (
          <h4 className="source">
            Companion titles similar to <strong className="accent-purple">your plot</strong>
          </h4>
        )}

        {allResults.length > 0 && (
          <div className="explore-actions">
            {canExploreLess && (
              <button type="button" className="explore-more-btn ghost" onClick={handleExploreLess}>
                <svg
                  className="explore-more-icon"
                  width="13"
                  height="13"
                  viewBox="0 0 16 16"
                  fill="none"
                  aria-hidden="true"
                >
                  <path d="M3.25 8H12.75" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
                </svg>
                <span>Explore Less</span>
              </button>
            )}

            <button
              type="button"
              className="explore-more-btn"
              onClick={handleExploreMore}
              disabled={loading || !canExploreMore}
            >
              <span>
                {loading && fetchedK > TOP_K ? "Loading…" : !canExploreMore ? "All Shown" : "Explore More"}
              </span>
              {!(loading && fetchedK > TOP_K) && canExploreMore && (
                <svg
                  className="explore-more-icon"
                  width="13"
                  height="13"
                  viewBox="0 0 16 16"
                  fill="none"
                  aria-hidden="true"
                >
                  <path
                    d="M8 3.25V12.75M3.25 8H12.75"
                    stroke="currentColor"
                    strokeWidth="1.6"
                    strokeLinecap="round"
                  />
                </svg>
              )}
            </button>
          </div>
        )}
      </div>

      {error && <p className="error">{error}</p>}

      {loading && results.length === 0 ? (
        <p className="muted small">Searching…</p>
      ) : results.length === 0 && !error ? (
        <p className="muted small">No similar movies found.</p>
      ) : (
        <ol className="similar">
          {results.map((m, i) => (
            <SimilarItem
              key={m.id}
              movie={m}
              rank={i + 1}
              predictedGenre={source ? source.genre : predictedGenre}
              onMoreLikeThis={(mv) => {
                setSource(mv);
                resetPagination();
              }}
            />
          ))}
        </ol>
      )}
    </section>
  );
}
