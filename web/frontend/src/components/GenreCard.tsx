import type { Prediction, TestMovie } from "../api";
import Bars from "./ui/Bars";
import Eyebrow from "./ui/Eyebrow";
import Verdict from "./ui/Verdict";

interface Props {
  data: Prediction;
  movie: TestMovie | null;
}

/** Task 1: genre classification. */
export default function GenreCard({ data, movie }: Props) {
  const top = data.scores[0];
  if (!top) return null;
  return (
    <section className="card task-card">
      <div className="task-card-top">
        <Eyebrow n={1} name="Genre" />
        <Verdict value={top.genre} confidence={top.score} ok={movie ? movie.genre === top.genre : null} />
        <Bars items={data.scores.slice(0, 4).map((s) => ({ label: s.genre, value: s.score }))} />
      </div>
      {data.key_words.length > 0 && (
        <div className="keywords">
          <span className="keywords-label">Key thematic tokens:</span>
          {data.key_words.slice(0, 6).map((k) => (
            <span key={k.word} className="token-chip">
              {k.word}
            </span>
          ))}
        </div>
      )}
    </section>
  );
}
