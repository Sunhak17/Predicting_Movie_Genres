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
  return (
    <section className="card">
      <Eyebrow n={1} name="Genre" />
      <Verdict value={top.genre} confidence={top.score} ok={movie ? movie.genre === top.genre : null} />
      <Bars items={data.scores.slice(0, 4).map((s) => ({ label: s.genre, value: s.score }))} />
      {data.key_words.length > 0 && (
        <p className="keywords">
          <span className="muted">Key words:</span> {data.key_words.slice(0, 6).map((k) => k.word).join(", ")}
        </p>
      )}
    </section>
  );
}
