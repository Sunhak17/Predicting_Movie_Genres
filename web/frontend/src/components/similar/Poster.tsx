import { useEffect, useState } from "react";
import { getPoster, getPosterByWiki, type Poster as PosterData } from "../../api";

interface Props {
  /** id in the similarity index (similar movies) … */
  movieId?: number;
  /** … or the Wikipedia link (identified movies) */
  wikiUrl?: string | null;
  title: string;
  size?: "small" | "medium" | "large";
}

/** Movie poster from Wikipedia, with a placeholder while loading or when there is no image. */
export default function Poster({ movieId, wikiUrl, title, size = "small" }: Props) {
  const [src, setSrc] = useState<string | null>(null);
  const [state, setState] = useState<"loading" | "ok" | "none">("loading");

  useEffect(() => {
    let cancelled = false;
    let request: Promise<PosterData> | null = null;
    if (movieId != null) request = getPoster(movieId);
    else if (wikiUrl) request = getPosterByWiki(wikiUrl);

    if (!request) {
      setState("none");
      return;
    }
    setState("loading");
    request.then((p) => {
      if (cancelled) return;
      setSrc(p.image);
      setState(p.image ? "ok" : "none");
    });
    return () => {
      cancelled = true;
    };
  }, [movieId, wikiUrl]);

  return (
    <span className={`poster ${size} ${state}`}>
      {state === "ok" && src ? (
        <img src={src} alt={`Poster of ${title}`} loading="lazy" onError={() => setState("none")} />
      ) : (
        <span className="poster-fallback" aria-hidden="true">
          <span className="material-symbols-outlined poster-glyph">movie</span>
          {size === "large" && <span className="poster-caption">Poster</span>}
        </span>
      )}
    </span>
  );
}
