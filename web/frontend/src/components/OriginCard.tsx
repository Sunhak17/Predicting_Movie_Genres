import type { OriginPrediction, TestMovie } from "../api";
import { nice } from "../utils/format";
import Bars from "./ui/Bars";
import Eyebrow from "./ui/Eyebrow";
import NotLoaded from "./ui/NotLoaded";
import Verdict from "./ui/Verdict";

interface Props {
  data: OriginPrediction | null;
  movie: TestMovie | null;
  /** origin classes of the model (null if the model isn't loaded) */
  origins: string[] | null;
}

/** Task 2: origin classification. */
export default function OriginCard({ data, movie, origins }: Props) {
  // raw origins are grouped into 8 film industries + "Other" (src/data/preprocess.py origin_group)
  const trueGroup = movie && origins && origins.includes(movie.origin_group) ? movie.origin_group : null;

  return (
    <section className="card task-card">
      <div className="task-card-top">
        <Eyebrow n={2} name="Origin" />
        {!data || data.scores.length === 0 ? (
          <NotLoaded notebook="05_model_training" />
        ) : (
          <>
            <Verdict
              value={nice(data.origin)}
              confidence={data.scores[0].score}
              ok={trueGroup ? trueGroup === data.origin : null}
            />
            <Bars items={data.scores.slice(0, 4).map((s) => ({ label: nice(s.origin), value: s.score }))} />
          </>
        )}
      </div>
    </section>
  );
}
