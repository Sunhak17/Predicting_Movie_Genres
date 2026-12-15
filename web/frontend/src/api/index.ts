export interface ModelInfo {
  model_name: string;
  cv_f1_macro: number | null;
  genres: string[];
  vocabulary_size: number;
  test_movies: number;
  origins: string[] | null;          // origin model classes; null = Task 2 model not saved yet
  all_origins: string[] | null;      // every origin in the similarity index (for the filter)
  similar_index_size: number | null; // null = Task 3 index not saved yet
}

export interface OriginPrediction {
  origin: string;
  scores: { origin: string; score: number }[];
}

export interface Prediction {
  genre: string; // best genre
  genres: { genre: string; score: number }[]; // genres to show (1-3 with the multi-label model)
  multi_label: boolean; // true: each score is a separate yes/no per genre (they don't add up to 1)
  score_type: string;
  scores: { genre: string; score: number }[];
  key_words: { word: string; weight: number }[];
  known_words: number;
  origin: OriginPrediction | null;
}

export interface MovieSummary {
  id: number;
  title: string;
  year: number;
  origin: string;
  genre: string;
  wiki_url: string | null;
}

export interface Poster {
  image: string | null; // Wikipedia thumbnail URL, or null if the article has no image
  wiki_url: string | null;
}

export interface SimilarMovie extends MovieSummary {
  snippet: string;
  similarity: number;
  shared_words: string[];
}

export interface SimilarResponse {
  query: MovieSummary | null; // the movie searched from, or null when searching from a plot
  results: SimilarMovie[];
}

export interface MatchMovie extends MovieSummary {
  similarity: number;
  exact: boolean; // true: the movie's own plot text; false: a summary that clearly points to it
}

export interface MovieDetail extends MovieSummary {
  plot: string;
}

export interface SimilarRequest {
  plot?: string;
  movie_id?: number;
  k: number;
  genre?: string;
  origin?: string;
}

export interface TestMovie {
  title: string;
  year: number;
  origin: string;
  origin_group: string; // origin model class (Hollywood, Bollywood, ..., Other)
  genre: string;
  plot: string;
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    const detail =
      typeof body?.detail === "string"
        ? body.detail
        : Array.isArray(body?.detail)
          ? body.detail
              .map((d: { msg?: string }) => d?.msg)
              .filter(Boolean)
              .join("; ") || `Request failed (${res.status})`
          : `Request failed (${res.status})`;
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

const postJson = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const getInfo = () => request<ModelInfo>("/api/v1/info");

export const getRandomMovie = () => request<TestMovie>("/api/v1/random-example");

export const predict = (plot: string) => request<Prediction>("/api/v1/predict", postJson({ plot }));

export const findSimilar = (req: SimilarRequest) => request<SimilarResponse>("/api/v1/similar", postJson(req));

/** the dataset movie this plot belongs to, or null */
export const findMatch = (plot: string) =>
  request<{ match: MatchMovie | null }>("/api/v1/match", postJson({ plot })).then((r) => r.match);

export const searchMovies = (q: string) =>
  request<MovieSummary[]>(`/api/v1/movies/search?q=${encodeURIComponent(q)}`);

export const getMovie = (id: number) => request<MovieDetail>(`/api/v1/movies/${id}`);

// posters are cached per movie for the whole session, so each one is requested only once
const posterCache = new Map<number, Promise<Poster>>();
export function getPoster(id: number): Promise<Poster> {
  if (!posterCache.has(id)) {
    const p = request<Poster>(`/api/v1/movies/${id}/poster`).catch(() => {
      posterCache.delete(id); // allow a retry later
      return { image: null, wiki_url: null };
    });
    posterCache.set(id, p);
  }
  return posterCache.get(id)!;
}
