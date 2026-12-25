import type { SearchResponse, Tone } from "./api";

const LABELS: Record<Tone, string> = { negative: "Frustrated", neutral: "Neutral", positive: "Happy" };

export function Mood({ mood }: { mood: NonNullable<SearchResponse["mood"]> }) {
  const tones = Object.keys(LABELS) as Tone[];
  return (
    <section aria-labelledby="mood" className="panel">
      <h2 id="mood">Mood of the discussion</h2>
      <div className="bar" aria-hidden="true">
        {tones.map((t) => (
          <span key={t} className={t} style={{ flexGrow: mood[t] }} />
        ))}
      </div>
      <dl>
        {tones.map((t) => (
          <div key={t}>
            <dt className={t}>{LABELS[t]}</dt>
            <dd>{Math.round(mood[t] * 100)}%</dd>
          </div>
        ))}
      </dl>
      <p>
        <small>Estimated by a model from {mood.posts} related posts. It can be wrong, and it never changes the order of the results.</small>
      </p>
    </section>
  );
}
