import type { ModelInfo, TestMovie } from "../api";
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
  loading,
  error,
  onPlotChange,
  onAnalyze,
  onClear,
}: Props) {
  return (
    <aside className="sidebar">
      {movie && (
        <p className="movie-meta">
          <span className="material-symbols-outlined meta-icon" aria-hidden="true">
            theaters
          </span>
          <span>
            Test movie: <strong>{movie.title}</strong> ({movie.year}, {nice(movie.origin)}, {movie.genre})
          </span>
        </p>
      )}

      <div className="input-panel">
        <textarea
          id="plot-input"
          value={plot}
          onChange={(e) => onPlotChange(e.target.value)}
          placeholder="Describe the movie plot in your own words, outline key scenes, character dynamics, or paste an existing synopsis..."
          rows={5}
        />
      </div>

      <div className="actions">
        <button type="button" className="btn secondary" onClick={onClear} disabled={loading}>
          Clear
        </button>
        <button type="button" className="btn primary" onClick={onAnalyze} disabled={loading || !plot.trim()}>
          <strong>{loading ? "Predicting…" : "Predict"}</strong>
        </button>
      </div>

      {error && <p className="error">{error}</p>}
    </aside>
  );
}
