export type Tone = "negative" | "neutral" | "positive";
export type Mode = "best" | "words" | "meaning";

export interface Community {
  name: string;
  questions: number;
  people: number;
}

export interface Post {
  title: string;
  excerpt: string;
  url: string;
  answers: number;
  votes: number;
  tags: string[];
  tone: Tone | null;
  why: { matching_words: Record<string, number>; words: number; meaning: number; reranker: { place: number; of: number } | null };
}

export interface SearchResponse {
  results: Post[];
  mood: ({ posts: number } & Record<Tone, number>) | null; // Null if the community was indexed without tone.
  took_ms: Record<string, number>;
}

export interface Person {
  name: string;
  url: string;
  chance: number;
  answered_similar: number;
  examples: { title: string; url: string }[];
}

async function get<T>(path: string, parameters: Record<string, string>, signal?: AbortSignal): Promise<T> {
  const response = await fetch(`/api/${path}?${new URLSearchParams(parameters)}`, signal ? { signal } : {});
  if (!response.ok) {
    const problem = (await response.json().catch(() => null)) as { detail?: unknown } | null;
    throw new Error(typeof problem?.detail === "string" ? problem.detail : `The server answered with status ${response.status}.`);
  }
  return (await response.json()) as T;
}

export const api = {
  communities: () => get<Community[]>("communities", {}),
  search: (community: string, q: string, mode: Mode, signal?: AbortSignal) => get<SearchResponse>("search", { community, q, mode }, signal),
  people: (community: string, q: string, signal?: AbortSignal) => get<{ people: Person[] }>("people", { community, q }, signal),
};
