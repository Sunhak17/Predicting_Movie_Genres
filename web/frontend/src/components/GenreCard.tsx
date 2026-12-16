import type { Prediction, TestMovie } from "../api";
import Bars from "./ui/Bars";
import Eyebrow from "./ui/Eyebrow";
import Verdict from "./ui/Verdict";

interface Props {
  data: Prediction;
  movie: TestMovie | null;
}

/** Task 1: genre classification (1-3 genres with the multi-label model). */
export default function GenreCard({ data, movie }: Props) {
  const shown = data.genres?.length ? data.genres : data.scores.slice(0, 1);
  if (!shown.length) return null;
  const names = shown.map((g) => g.genre);
  return (
    <section className="card task-card">
      <div className="task-card-top">
        <Eyebrow n={1} name={names.length > 1 ? "Genres" : "Genre"} />
        <Verdict
          value={names.join(" · ")}
          confidence={shown[0].score}
          ok={movie ? names.includes(movie.genre) : null}
        />
        <Bars items={data.scores.slice(0, 4).map((s) => ({ label: s.genre, value: s.score }))} />
      </div>
    </section>
  );
}
