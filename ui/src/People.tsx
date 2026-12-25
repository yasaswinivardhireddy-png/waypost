import type { Person } from "./api";

export function People({ people }: { people: Person[] }) {
  return (
    <section aria-labelledby="people" className="panel">
      <h2 id="people">People who can help</h2>
      {people.length === 0 && <p>Nobody has answered anything like this yet.</p>}
      <ul>
        {people.map((p) => (
          <li key={p.url}>
            <a href={p.url}>{p.name}</a>
            {p.answered_similar > 0 ? (
              <>
                <p>{p.answered_similar === 1 ? "Answered a similar question:" : `Answered ${p.answered_similar} similar questions, such as:`}</p>
                <ul>
                  {p.examples.map((e) => (
                    <li key={e.url}>
                      <a href={e.url}>{e.title}</a>
                    </li>
                  ))}
                </ul>
              </>
            ) : (
              <p>Active on this topic</p>
            )}
          </li>
        ))}
      </ul>
    </section>
  );
}
