import { useEffect, useState } from "react";
import {
  findMatch,
  getInfo,
  getRandomMovie,
  predict,
  type MatchMovie,
  type ModelInfo,
  type Prediction,
  type TestMovie,
} from "../api";
import GenreCard from "../components/GenreCard";
import MatchCard, { NoMatchCard } from "../components/MatchCard";
import OriginCard from "../components/OriginCard";
import Sidebar from "../components/InputMoviePlot";
import SimilarCard from "../components/similar/SimilarCard";

export default function HomePage() {
  const [info, setInfo] = useState<ModelInfo | null>(null);
  const [plot, setPlot] = useState("");
  const [movie, setMovie] = useState<TestMovie | null>(null);
  const [activeSample, setActiveSample] = useState<string | null>(null);
  const [result, setResult] = useState<Prediction | null>(null);
  // dataset movie the plot belongs to; null = none found, undefined = lookup unavailable
  const [match, setMatch] = useState<MatchMovie | null | undefined>(undefined);
  const [analyzedPlot, setAnalyzedPlot] = useState(""); // the plot behind `result`
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    getInfo()
      .then(setInfo)
      .catch(() => setError("Can't reach the backend. Is it running on port 8000?"));
  }, []);

  async function run(text: string) {
    if (!text.trim()) return;
    setLoading(true);
    setError(null);
    try {
      if (!info) {
        const latestInfo = await getInfo().catch(() => null);
        if (latestInfo) setInfo(latestInfo);
      }
      // a failed match lookup (e.g. no similarity index) just means no match card
      const [prediction, matched] = await Promise.all([predict(text), findMatch(text).catch(() => undefined)]);
      setResult(prediction);
      setMatch(matched);
      setAnalyzedPlot(text);
    } catch (e) {
      setResult(null);
      setMatch(undefined);
      setError((e as Error).message);
    } finally {
      setLoading(false);
    }
  }

  function handlePlotChange(text: string) {
    setPlot(text);
    setMovie(null);
    setActiveSample(null);
  }

  function handleSample(label: string, text: string) {
    setMovie(null);
    setActiveSample(label);
    setPlot(text);
    run(text);
  }

  async function handleRandom() {
    setLoading(true);
    setError(null);
    setActiveSample(null);
    try {
      const m = await getRandomMovie();
      setMovie(m);
      setPlot(m.plot);
      await run(m.plot);
    } catch (e) {
      setLoading(false);
      setError((e as Error).message);
    }
  }

  function handleClear() {
    setPlot("");
    setAnalyzedPlot("");
    setMovie(null);
    setActiveSample(null);
    setResult(null);
    setMatch(undefined);
    setError(null);
  }

  return (
    <div className="app-shell">
      <nav className="topbar" aria-label="Top bar">
        <div className="topbar-inner">
          <span className="brand">CinePredict</span>
          <label className="theme-toggle" aria-label="Toggle Light and Dark Mode" title="Toggle Light and Dark Mode">
            <input type="checkbox" className="theme-toggle-input" />
            <span className="theme-toggle-track" aria-hidden="true">
              <span className="material-symbols-outlined track-sun">light_mode</span>
              <span className="material-symbols-outlined track-moon">dark_mode</span>
            </span>
            <span className="theme-toggle-thumb" aria-hidden="true">
              <span className="material-symbols-outlined thumb-sun">light_mode</span>
              <span className="material-symbols-outlined thumb-moon">dark_mode</span>
            </span>
          </label>
        </div>
      </nav>

      <div className="stage">
        <div className="ambient-vignette" aria-hidden="true" />
        <div className="ambient-halo" aria-hidden="true" />

        <div className="page">
          <header className="header">
            <h1>
              Turn any plot idea into instant{" "}
              <span className="hero-gradient">cinematic intelligence.</span>
            </h1>
            <p className="subtitle">
              Type, paste, or explore any synopsis to forecast genres, box-office archetypes,
              audience sentiment, and matching cult classics.
            </p>
          </header>

          <div className="layout">
            <Sidebar
              info={info}
              plot={plot}
              movie={movie}
              activeSample={activeSample}
              loading={loading}
              error={error}
              onPlotChange={handlePlotChange}
              onSample={handleSample}
              onRandom={handleRandom}
              onAnalyze={() => run(plot)}
              onClear={handleClear}
            />

            <main className="results">
              {!result ? (
                <section className="card span-2 placeholder">
                  <p className="muted">
                    {loading ? "Predicting…" : "Paste or type a movie plot above, then press Predict."}
                  </p>
                </section>
              ) : (
                <>
                  {match ? <MatchCard key={match.id} movie={match} /> : match === null && <NoMatchCard />}
                  <GenreCard data={result} movie={movie} />
                  <OriginCard data={result.origin} movie={movie} origins={info?.origins ?? null} />
                  <SimilarCard
                    key={analyzedPlot}
                    plot={analyzedPlot}
                    predictedGenre={result.genre}
                    enabled={info?.similar_index_size != null}
                    matchId={match?.id ?? null}
                  />
                </>
              )}
            </main>
          </div>
        </div>
      </div>
    </div>
  );
}
