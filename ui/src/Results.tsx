import type { Post } from "./api";

const endings: Record<string, string> = { one: "st", two: "nd", few: "rd", other: "th" };
const rules = new Intl.PluralRules("en", { type: "ordinal" });
const ordinal = (n: number) => `${n}${endings[rules.select(n)]}`;

function Share({ label, value, help }: { label: string; value: number; help: string }) {
  return (
    <div className="share">
      <span>{label}</span>
      <meter min={0} max={1} value={value} aria-label={`${label}: ${help}`} />
      <span>{Math.round(value * 100)}%</span>
    </div>
  );
}

function Why({ post }: { post: Post }) {
  const words = Object.entries(post.why.matching_words);
  return (
    <details>
      <summary>Why is this here?</summary>
      <Share label="Same meaning" value={Math.max(0, post.why.meaning)} help="similarity of the question and the post" />
      {post.why.reranker && (
        <p>
          The model that reads both texts placed it {ordinal(post.why.reranker.place)} of {post.why.reranker.of}.
        </p>
      )}
      <p>
        {words.length ? "Shared words, strongest first: " : "It shares no words with your question."}
        {words.map(([word, score]) => (
          <span key={word} className="word">
            {word} <small>{score.toFixed(1)}</small>
          </span>
        ))}
      </p>
    </details>
  );
}

export function Results({ posts }: { posts: Post[] }) {
  if (!posts.length) return <p>Nothing similar was found. Try other words.</p>;
  return (
    <section aria-labelledby="posts">
      <h2 id="posts">Similar questions</h2>
      <ol className="posts">
        {posts.map((p) => (
          <li key={p.url}>
            <h3>
              <a href={p.url}>{p.title}</a>
            </h3>
            <p>{p.excerpt}</p>
            <p className="facts">
              <span className={p.answers ? "answered" : ""}>
                {p.answers === 1 ? "1 answer" : p.answers ? `${p.answers} answers` : "No answers yet"}
              </span>
              <span>{p.votes === 1 ? "1 vote" : `${p.votes} votes`}</span>
              <span>{p.tags.join(", ")}</span>
            </p>
            <Why post={p} />
          </li>
        ))}
      </ol>
    </section>
  );
}
