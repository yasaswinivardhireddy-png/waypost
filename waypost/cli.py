"""Command line: waypost <command>. Run `waypost <command> --help` for the options."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from . import benchmark, downloads

RELEASE = "https://github.com/yasaswinivardhireddy-png/waypost/releases/download/{tag}/{file}"
DATA, MODELS = "data-v1", "models-v1"
MODEL_FILES = ("retriever.int8.onnx", "reranker.int8.onnx", "sentiment.int8.onnx", "people.json", "vocab.txt")
# Largest differences that the audit accepts. A model beyond them is not released.
LIMITS = {"gender_gap": 0.03, "race_gap": 0.03, "read_as_negative": 0.05}


def write(result: Any, path: Path | None) -> None:
    text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


def models_folder(a: argparse.Namespace) -> Path:
    """The folder given with --models, or the published models."""
    if a.models:
        return Path(a.models)
    folder = a.data / "models" / MODELS
    for file in MODEL_FILES:
        downloads.fetch(RELEASE.format(tag=MODELS, file=file), folder / file)
    return folder


def train(a: argparse.Namespace) -> None:
    common = {"threads": max(1, (os.cpu_count() or 1) // a.workers), "mixed": a.mixed, "seed": a.seed}
    base = downloads.model(a.model, a.data / "models")
    output = a.output or Path("runs") / a.model
    if a.model == "sentiment":
        from . import train_sentiment as sentiment

        sentiment.train(sentiment.Settings(a.data, base, output, fair=not a.plain, **common), a.workers)
        return
    pairs, development = (downloads.fetch(RELEASE.format(tag=DATA, file=f), a.data / f) for f in ("train_pairs.npz", "dev_pairs.npz"))
    if a.model == "retriever":
        from . import train_retriever as retriever

        retriever.train(retriever.Settings(pairs, development, base, output, epochs=a.epochs, **common), a.workers)
    else:
        from . import train_reranker as reranker

        reranker.train(reranker.Settings(pairs, development, base, output, **common), a.workers)


def export(a: argparse.Namespace) -> None:
    from .export import export as run

    trained = a.trained or downloads.model(a.model, a.data / "models")
    if not (trained / "vocab.txt").exists():
        (trained / "vocab.txt").write_bytes((downloads.model(a.model, a.data / "models") / "vocab.txt").read_bytes())
    print(run(a.model, trained, a.output))


def evaluate(a: argparse.Namespace) -> None:
    from .encoders import Models
    from .evaluate import evaluate_forum

    models = Models(models_folder(a), a.threads)
    for forum in a.forums or benchmark.FORUMS:
        write(evaluate_forum(forum, a.data, models, a.vectors), a.output / f"{forum}.json")


def summarize(a: argparse.Namespace) -> None:
    from .evaluate import summarize as run
    from .evaluate import table

    summary = run(sorted(a.results.glob("*.json")))
    write(summary, a.output)
    print(table(summary))


def tune(a: argparse.Namespace) -> None:
    from .encoders import Models
    from .evaluate import tune as run

    write(run(a.communities, Models(models_folder(a), a.threads), a.questions), a.output)


def speed(a: argparse.Namespace) -> None:
    import numpy as np

    from .encoders import Models
    from .evaluate import speed as run

    forums = [benchmark.load(a.data / "benchmark", f) for f in a.forums or benchmark.FORUMS]
    vectors = np.concatenate([np.load(a.vectors / f"{f.name}.npy") for f in forums])
    questions = [q for f in forums for q in f.queries]
    chosen = np.random.default_rng(0).choice(len(questions), min(a.questions, len(questions)), replace=False)
    write(run([d for f in forums for d in f.documents], vectors, [questions[i] for i in chosen], Models(models_folder(a), a.threads)), a.output)


def audit(a: argparse.Namespace) -> None:
    from . import sentiment
    from .audit import audit as run
    from .audit import group_scores
    from .encoders import Models

    models = Models(models_folder(a), a.threads)
    predict = lambda texts: models.tone(models.tokens(texts))
    tweets, posts = sentiment.load_tweets(a.data, "test"), sentiment.load_stack_overflow(a.data, "test")
    result: dict[str, Any] = {
        "tweets_macro_recall": sentiment.macro_recall(tweets.labels, predict(tweets.texts).argmax(1)),
        "stack_overflow_macro_f1": sentiment.macro_f1(posts.labels, predict(posts.texts).argmax(1)),
    } | run(predict, a.data)
    write({**{k: round(v, 5) for k, v in result.items()}, "limits": LIMITS, "groups": group_scores(predict)}, a.output)
    if failed := [k for k, limit in LIMITS.items() if result[k] > limit]:
        raise SystemExit(f"The model is not fair enough: {', '.join(f'{k} is {result[k]:.3f}, the limit is {LIMITS[k]}' for k in failed)}")
    print("The model is within all limits.")


def people(a: argparse.Namespace) -> None:
    import numpy as np

    from .collection import open_searcher
    from .community import Community
    from .encoders import QUERY_TOKENS, Models
    from .people_ranker import Month, Ranker, compare, examples, replay

    models = Models(models_folder(a), a.threads or 1)

    def months(folder: Path, oldest: int, newest: int, seed: int) -> tuple[Community, list[Month]]:
        c, searcher = Community.open(folder), open_searcher(folder, models)

        def similar(question: int, before: int) -> tuple[Any, Any]:
            tokens = models.tokens([c.titles[question]], QUERY_TOKENS)
            found = searcher.candidates(c.titles[question], models.vectors(tokens)[0], 0, before)
            return found.ids[:50], found.scores[:50]

        return c, list(replay(c, similar, oldest, newest, a.per_month, seed))

    # The year before the last one is for training, the last year for testing.
    training = [examples(months(folder, 24, 12, 0)[1]) for folder in a.train]
    ranker = Ranker.fit(np.concatenate([x for x, _ in training]), np.concatenate([y for _, y in training]))
    a.output.mkdir(parents=True, exist_ok=True)
    ranker.save(a.output / "people.json")
    result: dict[str, Any] = {"trained_on": [f.name for f in a.train], "questions_per_month": a.per_month}
    for folder in [*a.test, *a.train]:
        c, test = months(folder, 12, 0, 1)
        result[folder.name] = {"questions": sum(len(m.questions) for m in test), "members": len(test[-1].people.users)} | compare(c, test, ranker)
        print(folder.name, json.dumps(result[folder.name], indent=1), flush=True)
    write(result, a.output / "people-evaluation.json")


def index(a: argparse.Namespace) -> None:
    from .collection import build
    from .encoders import Models

    models = Models(models_folder(a), a.threads)
    for dump in a.dumps:
        name = dump.name.removesuffix(".com").removesuffix(".stackexchange")
        build(dump, a.output / name, models, tone=not a.no_tone)


def serve(a: argparse.Namespace) -> None:
    import uvicorn

    from .encoders import Models
    from .people_ranker import Ranker
    from .serve import create_app

    folder = models_folder(a)
    collections = sorted(f for f in a.index.iterdir() if (f / "text.idx").exists())
    page = Path(__file__).parent.parent / "ui" / "dist"
    uvicorn.run(
        create_app(collections, Models(folder, a.threads), Ranker.load(folder / "people.json"), page), host=a.host, port=a.port, log_level="warning"
    )


def main() -> None:
    parser = argparse.ArgumentParser(prog="waypost", description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"), help="where downloads are kept")
    commands = parser.add_subparsers(required=True, metavar="command")

    def command(run: Any, text: str, *, models: bool = False) -> argparse.ArgumentParser:
        p = commands.add_parser(run.__name__, help=text, description=text)
        p.set_defaults(run=run)
        if models:
            p.add_argument("--models", type=Path, help="folder with exported models; the published ones by default")
            p.add_argument("--threads", type=int, help="threads for the models; all processors by default")
        return p

    p = command(train, "Train a model from public data.")
    p.add_argument("model", choices=tuple(downloads.MODELS))
    p.add_argument("--output", type=Path)
    p.add_argument("--workers", type=int, default=1, help="processes that train together")
    p.add_argument("--mixed", action="store_true", help="use bfloat16; fast on processors with bf16 instructions")
    p.add_argument("--epochs", type=float, default=1.0, help="passes over the data (retriever only)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--plain", action="store_true", help="sentiment only: train without bias mitigation, for comparison")

    p = command(export, "Convert a trained model to ONNX with int8 weights.")
    p.add_argument("model", choices=tuple(downloads.MODELS))
    p.add_argument("--trained", type=Path, help="folder with the trained model; the public base model by default")
    p.add_argument("--output", type=Path, required=True)

    p = command(evaluate, "Measure search on the benchmark forums.", models=True)
    p.add_argument("forums", nargs="*", help="all twelve by default")
    p.add_argument("--output", type=Path, default=Path("runs/evaluation"))
    p.add_argument("--vectors", type=Path, help="also save the vectors of all posts here")

    p = command(summarize, "Average the results of all forums.")
    p.add_argument("results", type=Path, help="folder written by `waypost evaluate`")
    p.add_argument("--output", type=Path)

    p = command(tune, "Try settings of the blend on communities outside the benchmark.", models=True)
    p.add_argument("communities", nargs="+", type=Path, help="folders written by `waypost index`")
    p.add_argument("--questions", type=int, default=600)
    p.add_argument("--output", type=Path)

    p = command(speed, "Measure latency with all forums in one index.", models=True)
    p.add_argument("forums", nargs="*")
    p.add_argument("--vectors", type=Path, required=True, help="folder written by `waypost evaluate --vectors`")
    p.add_argument("--questions", type=int, default=2000)
    p.add_argument("--output", type=Path)

    p = command(audit, "Measure accuracy and bias of the sentiment model. Fails if a limit is exceeded.", models=True)
    p.add_argument("--output", type=Path)

    p = command(index, "Index communities from the Stack Exchange data dump.", models=True)
    p.add_argument("dumps", nargs="+", type=Path, help="folders with Posts.xml, PostLinks.xml and Users.xml, such as android.stackexchange.com")
    p.add_argument("--output", type=Path, default=Path("data/index"))
    p.add_argument("--no-tone", action="store_true", help="skip the sentiment of the posts, which only the web page shows")

    p = command(people, "Train the ranker of people search on some communities and test it on others.", models=True)
    p.add_argument("--train", nargs="+", type=Path, required=True, help="folders written by `waypost index`")
    p.add_argument("--test", nargs="+", type=Path, required=True)
    p.add_argument("--per-month", type=int, default=150, help="questions sampled from each month")
    p.add_argument("--output", type=Path, default=Path("runs/people"))

    p = command(serve, "Start the web page and the API.", models=True)
    p.add_argument("--index", type=Path, default=Path("data/index"))
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)

    a = parser.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
