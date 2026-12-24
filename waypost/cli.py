"""Command line: waypost <command>. Run `waypost <command> --help` for the options."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

RELEASE = "https://github.com/yasaswinivardhireddy-png/waypost/releases/download/{tag}/{file}"


def _train(a: argparse.Namespace) -> None:
    from . import downloads

    common = {"threads": max(1, (os.cpu_count() or 1) // a.workers), "mixed": a.mixed, "seed": a.seed}
    base = downloads.model(a.model, a.data / "models")
    output = a.output or Path("runs") / a.model
    if a.model == "sentiment":
        from .train_sentiment import Settings, train

        train(Settings(a.data, base, output, fair=not a.plain, **common), a.workers)
        return
    pairs, development = (downloads.fetch(RELEASE.format(tag="data-v1", file=f), a.data / f) for f in ("train_pairs.npz", "dev_pairs.npz"))
    if a.model == "retriever":
        from . import train_retriever as retriever

        retriever.train(retriever.Settings(pairs, development, base, output, epochs=a.epochs, **common), a.workers)
    else:
        from . import train_reranker as reranker

        reranker.train(reranker.Settings(pairs, development, base, output, **common), a.workers)


def main() -> None:
    parser = argparse.ArgumentParser(prog="waypost", description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"), help="where downloads are kept")
    commands = parser.add_subparsers(required=True)

    train = commands.add_parser("train", help="train a model from public data")
    train.add_argument("model", choices=("retriever", "reranker", "sentiment"))
    train.add_argument("--output", type=Path)
    train.add_argument("--workers", type=int, default=1, help="processes that train together")
    train.add_argument("--mixed", action="store_true", help="use bfloat16; fast on processors with bf16 instructions")
    train.add_argument("--epochs", type=float, default=1.0, help="passes over the data (retriever only)")
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--plain", action="store_true", help="sentiment only: train without bias mitigation, for comparison")
    train.set_defaults(run=_train)

    a = parser.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
