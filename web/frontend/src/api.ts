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
  genre: string;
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

export interface Candidate {
  title: string;
  year: number;
  origin: string;
  genre: string | null;
  director: string | null;
  cast: string | null;
  wiki_url: string | null;
  snippet: string;
  score: number;
}

export interface MatchResponse {
  /** confident = "this is probably…", possible = "is it one of these?", not_found */
  status: "confident" | "possible" | "not_found";
  method: "hybrid" | "exact";
  candidates: Candidate[];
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

export const getInfo = () => request<ModelInfo>("/api/info");

export const getRandomMovie = () => request<TestMovie>("/api/random-example");

export const predict = (plot: string) => request<Prediction>("/api/predict", postJson({ plot }));

export const matchMovie = (plot: string) => request<MatchResponse>("/api/match", postJson({ plot }));

export const findSimilar = (req: SimilarRequest) => request<SimilarResponse>("/api/similar", postJson(req));

export const searchMovies = (q: string) =>
  request<MovieSummary[]>(`/api/movies/search?q=${encodeURIComponent(q)}`);

export const getMovie = (id: number) => request<MovieDetail>(`/api/movies/${id}`);

// posters are cached per movie for the whole session, so each one is requested only once
const posterCache = new Map<number, Promise<Poster>>();
export function getPoster(id: number): Promise<Poster> {
  if (!posterCache.has(id)) {
    const p = request<Poster>(`/api/movies/${id}/poster`).catch(() => {
      posterCache.delete(id); // allow a retry later
      return { image: null, wiki_url: null };
    });
    posterCache.set(id, p);
  }
  return posterCache.get(id)!;
}

// same idea, but looked up by Wikipedia link (identification results have no index id)
const posterByWikiCache = new Map<string, Promise<Poster>>();
export function getPosterByWiki(wikiUrl: string): Promise<Poster> {
  if (!posterByWikiCache.has(wikiUrl)) {
    const p = request<Poster>(`/api/poster?wiki=${encodeURIComponent(wikiUrl)}`).catch(() => {
      posterByWikiCache.delete(wikiUrl);
      return { image: null, wiki_url: wikiUrl };
    });
    posterByWikiCache.set(wikiUrl, p);
  }
  return posterByWikiCache.get(wikiUrl)!;
}
