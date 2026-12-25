import { cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import axe from "axe-core";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { App } from "./App";

const post = {
  title: "Battery drains overnight",
  excerpt: "Since the update my phone is empty every morning.",
  url: "https://android.stackexchange.com/q/1",
  answers: 3,
  votes: 1,
  tags: ["battery"],
  tone: "negative",
  why: { matching_words: { batteri: 4.2, drain: 3.1 }, words: 7.3, meaning: 0.81, reranker: { place: 2, of: 20 } },
};
const mood = { posts: 50, negative: 0.5, neutral: 0.4, positive: 0.1 };
const helpers = [
  { name: "Ana", url: "https://android.stackexchange.com/users/7", chance: 0.3, answered_similar: 2, examples: [{ title: "Drain in standby", url: "https://android.stackexchange.com/q/2" }] },
  { name: "Bo", url: "https://android.stackexchange.com/users/8", chance: 0.1, answered_similar: 0, examples: [] },
];

let calls: URL[];
let results: unknown[];
let moodOrNot: typeof mood | null;
beforeEach(() => {
  calls = [];
  results = [post];
  moodOrNot = mood;
  window.history.replaceState(null, "", "/");
  vi.stubGlobal("fetch", (path: string) => {
    const url = new URL(path, "http://localhost");
    calls.push(url);
    if (url.searchParams.get("q") === "broken") return Promise.resolve(Response.json({ detail: "The index is being rebuilt." }, { status: 503 }));
    const answers: Record<string, unknown> = {
      "/api/communities": [
        { name: "android", questions: 58621, people: 9000 },
        { name: "webmasters", questions: 38235, people: 8000 },
      ],
      "/api/search": { results, mood: moodOrNot, took_ms: { "read question": 4, "find candidates": 6 } },
      "/api/people": { people: helpers },
    };
    return Promise.resolve(Response.json(answers[url.pathname]));
  });
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

async function searchFor(question: string) {
  const user = userEvent.setup();
  render(<App />);
  await screen.findByRole("option", { name: /android/ });
  await user.type(screen.getByRole("searchbox", { name: "Your question" }), `${question}{Enter}`);
  return user;
}

test("shows similar posts with the reasons, the people and the mood", async () => {
  await searchFor("battery drain");
  expect((await screen.findByRole("link", { name: post.title })).getAttribute("href")).toBe(post.url);
  expect(screen.getByRole("status").textContent).toBe("1 post in 10 ms");
  expect(screen.getByText("batteri")).toBeTruthy();
  expect(screen.getByRole("meter", { name: /Same meaning/ }).getAttribute("value")).toBe("0.81");
  expect(screen.getByText("The model that reads both texts placed it 2nd of 20.")).toBeTruthy();
  const people = screen.getByRole("region", { name: "People who can help" });
  expect(within(people).getByRole("link", { name: "Drain in standby" })).toBeTruthy();
  expect(within(people).getByText("Active on this topic")).toBeTruthy();
  expect(within(screen.getByRole("region", { name: "Mood of the discussion" })).getByText("50%")).toBeTruthy();
});

test("keeps the search in the address and repeats it for another ranking or community", async () => {
  const user = await searchFor("battery drain");
  await screen.findByRole("link", { name: post.title });
  expect(window.location.search).toBe("?community=android&q=battery+drain&mode=best");
  await user.click(screen.getByRole("radio", { name: "Same words" }));
  await user.selectOptions(screen.getByRole("combobox", { name: "Community" }), "webmasters");
  await screen.findByText("1 post in 10 ms");
  const last = calls.filter((c) => c.pathname === "/api/search").at(-1)!;
  expect(Object.fromEntries(last.searchParams)).toEqual({ community: "webmasters", q: "battery drain", mode: "words" });
});

test("leaves out the mood if the community has none", async () => {
  moodOrNot = null;
  await searchFor("battery drain");
  await screen.findByRole("link", { name: post.title });
  expect(screen.queryByRole("region", { name: "Mood of the discussion" })).toBeNull();
});

test("explains problems and empty results", async () => {
  const user = await searchFor("broken");
  expect((await screen.findByRole("alert")).textContent).toBe("The index is being rebuilt.");
  results = [];
  await user.clear(screen.getByRole("searchbox"));
  await user.type(screen.getByRole("searchbox"), "zebra{Enter}");
  expect(await screen.findByText(/Nothing similar was found/)).toBeTruthy();
  expect(screen.queryByRole("alert")).toBeNull();
});

test("has no accessibility violations that axe can find", async () => {
  await searchFor("battery drain");
  await screen.findByRole("link", { name: post.title });
  const report = await axe.run(document.body, { rules: { "color-contrast": { enabled: false } } }); // jsdom does not lay out pages.
  expect(report.violations.map((v) => `${v.id}: ${v.nodes[0]?.html}`)).toEqual([]);
});
