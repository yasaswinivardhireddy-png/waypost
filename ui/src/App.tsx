import { useEffect, useState, type FormEvent } from "react";
import { api, type Community, type Mode, type Person, type SearchResponse } from "./api";
import { Mood } from "./Mood";
import { People } from "./People";
import { Results } from "./Results";

const MODES: { value: Mode; label: string }[] = [
  { value: "best", label: "Best match" },
  { value: "words", label: "Same words" },
  { value: "meaning", label: "Same meaning" },
];

interface Request {
  community: string;
  question: string;
  mode: Mode;
}

/** The address holds the search, so that it can be shared and the back button works. */
function fromAddress(): Request {
  const p = new URLSearchParams(window.location.search);
  const mode = MODES.find((m) => m.value === p.get("mode"))?.value ?? "best";
  return { community: p.get("community") ?? "", question: p.get("q") ?? "", mode };
}

export function App() {
  const [communities, setCommunities] = useState<Community[]>([]);
  const [request, setRequest] = useState<Request>(fromAddress);
  const [draft, setDraft] = useState(request.question);
  const [found, setFound] = useState<SearchResponse | null>(null);
  const [people, setPeople] = useState<Person[] | null>(null);
  const [problem, setProblem] = useState("");
  const [busy, setBusy] = useState(false);
  const community = request.community || communities[0]?.name || "";

  useEffect(() => {
    api.communities().then(setCommunities, (e: Error) => setProblem(e.message));
    const back = () => {
      const next = fromAddress();
      setRequest(next);
      setDraft(next.question);
    };
    window.addEventListener("popstate", back);
    return () => window.removeEventListener("popstate", back);
  }, []);

  useEffect(() => {
    if (!request.question || !community) return;
    const cancel = new AbortController();
    setBusy(true);
    setProblem("");
    const failed = (e: Error) => {
      if (e.name !== "AbortError") setProblem(e.message);
    };
    const posts = api.search(community, request.question, request.mode, cancel.signal).then(setFound, failed);
    const helpers = api.people(community, request.question, cancel.signal).then((r) => setPeople(r.people), failed);
    void Promise.allSettled([posts, helpers]).then(() => {
      if (!cancel.signal.aborted) setBusy(false);
    });
    return () => cancel.abort();
  }, [community, request.question, request.mode]);

  function go(change: Partial<Request>) {
    const next = { ...request, community, ...change };
    window.history.pushState(null, "", `?${new URLSearchParams({ community: next.community, q: next.question, mode: next.mode })}`);
    setRequest(next);
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    if (draft.trim().length > 1) go({ question: draft.trim() });
  }

  const count = found?.results.length ?? 0;
  const time = found ? Math.round(Object.values(found.took_ms).reduce((a, b) => a + b, 0)) : 0;

  return (
    <>
      <header>
        <h1>Waypost</h1>
        <p>Finds the post that already answers your question, or the people who can.</p>
      </header>
      <main>
        <form role="search" onSubmit={submit}>
          <div className="field">
            <label htmlFor="community">Community</label>
            <select id="community" value={community} onChange={(e) => go({ community: e.target.value })}>
              {communities.map((c) => (
                <option key={c.name} value={c.name}>
                  {c.name} ({c.questions.toLocaleString("en")} posts)
                </option>
              ))}
            </select>
          </div>
          <div className="field wide">
            <label htmlFor="question">Your question</label>
            <input
              id="question"
              type="search"
              value={draft}
              maxLength={300}
              placeholder="My battery drains overnight"
              onChange={(e) => setDraft(e.target.value)}
            />
          </div>
          <button type="submit">Search</button>
          <fieldset>
            <legend>Rank by</legend>
            {MODES.map((m) => (
              <label key={m.value}>
                <input type="radio" name="mode" checked={request.mode === m.value} onChange={() => go({ mode: m.value })} />
                {m.label}
              </label>
            ))}
          </fieldset>
        </form>

        {problem && (
          <p role="alert" className="problem">
            {problem}
          </p>
        )}
        <p role="status" className="status">
          {busy ? "Searching…" : found ? `${count} ${count === 1 ? "post" : "posts"} in ${time} ms` : ""}
        </p>

        {found && (
          <div className="columns" aria-busy={busy}>
            <Results posts={found.results} />
            <div>
              {people && <People people={people} />}
              {count > 0 && found.mood && <Mood mood={found.mood} />}
            </div>
          </div>
        )}
      </main>
      <footer>
        Posts were written by the users of <a href="https://stackexchange.com">Stack Exchange</a> and are licensed{" "}
        <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a>.
      </footer>
    </>
  );
}
