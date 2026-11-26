import type { ModelInfo, TestMovie } from "../api";
import { MIN_WORDS, SAMPLES } from "../constants";
import { nice } from "../utils/format";

interface Props {
  info: ModelInfo | null;
  plot: string;
  movie: TestMovie | null;
  activeSample: string | null;
  loading: boolean;
  error: string | null;
  onPlotChange: (text: string) => void;
  onSample: (label: string, plot: string) => void;
  onRandom: () => void;
  onAnalyze: () => void;
  onClear: () => void;
}

export default function Sidebar({
  plot,
  movie,
  activeSample,
  loading,
  error,
  onPlotChange,
  onSample,
  onRandom,
  onAnalyze,
  onClear,
}: Props) {
  const words = plot.trim() ? plot.trim().split(/\s+/).length : 0;

  return (
    <aside className="card sidebar">
      <h2>Plot summary</h2>

      {movie && (
        <p className="movie-meta">
          Test movie: <strong>{movie.title}</strong> ({movie.year}, {nice(movie.origin)}, {movie.genre})
        </p>
      )}

      <div>
        <textarea
          value={plot}
          onChange={(e) => onPlotChange(e.target.value)}
          placeholder="Paste or type a movie plot…"
          rows={9}
        />
        <p className={`hint ${words > 0 && words < MIN_WORDS ? "warn" : ""}`}>
          {words} words · at least {MIN_WORDS} words recommended
        </p>
      </div>

      <div>
        <h3 className="label">Try a sample plot</h3>
        <div className="chips">
          {SAMPLES.map((s) => (
            <button
              key={s.label}
              className={`chip ${activeSample === s.label ? "active" : ""}`}
              onClick={() => onSample(s.label, s.plot)}
              disabled={loading}
            >
              {s.label}
            </button>
          ))}
          <button className="chip dashed" onClick={onRandom} disabled={loading}>
            🎲 Random test movie
          </button>
        </div>
      </div>

      <div className="actions">
        <button className="btn secondary" onClick={onClear} disabled={loading}>
          Clear
        </button>
        <button className="btn primary" onClick={onAnalyze} disabled={loading || !plot.trim()}>
          {loading ? "Predicting…" : "Predict"}
        </button>
      </div>
      {error && <p className="error">{error}</p>}
    </aside>
  );
}
