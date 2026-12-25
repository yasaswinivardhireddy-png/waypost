"""Runs the exported models with ONNX Runtime. Serving needs neither PyTorch nor a tokenizer library."""

from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray

from .engine import Tokenizer

CLS, SEP = 101, 102
QUERY_TOKENS, DOCUMENT_TOKENS = 30, 94
Tokens = NDArray[np.integer]


class _Model:
    def __init__(self, path: Path, threads: int | None) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads or os.cpu_count() or 1
        options.log_severity_level = 3
        # Idle threads sleep between requests, so that other work on the machine is not slowed down.
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def run(self, ids: NDArray[np.int64], types: NDArray[np.int64] | None = None) -> NDArray[np.float32]:
        inputs = {"ids": ids, "mask": (ids != 0).astype(np.int64)}
        if types is not None:
            inputs["types"] = types
        return self.session.run(None, inputs)[0]


def _batches(lengths: NDArray[np.integer], size: int) -> Iterator[NDArray[np.int64]]:
    """Rows of similar length together, so that little time goes into padding."""
    order = np.argsort(lengths, kind="stable")
    return (order[i : i + size] for i in range(0, len(order), size))


def single(tokens: Tokens) -> NDArray[np.int64]:
    """[CLS] tokens [SEP], cut to the longest row."""
    length = (tokens != 0).sum(1)
    out = np.zeros((len(tokens), int(length.max(initial=0)) + 2), np.int64)
    out[:, 1:-1] = tokens[:, : out.shape[1] - 2]
    out[:, 0] = CLS
    out[np.arange(len(tokens)), length + 1] = SEP
    return out


def paired(question: Tokens, documents: Tokens) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """[CLS] question [SEP] document [SEP] for one question and many documents, and the segment of each token."""
    q = question[question != 0]
    length = (documents != 0).sum(1)
    start = len(q) + 2
    ids = np.zeros((len(documents), start + int(length.max(initial=0)) + 1), np.int64)
    ids[:, 0], ids[:, 1 : start - 1], ids[:, start - 1] = CLS, q, SEP
    ids[:, start:-1] = documents[:, : ids.shape[1] - start - 1]
    ids[np.arange(len(documents)), start + length] = SEP
    types = ((np.arange(ids.shape[1])[None] >= start) & (ids != 0)).astype(np.int64)
    return ids, types


class Models:
    """The retriever, the reranker and the sentiment model, with their tokenizer."""

    def __init__(self, folder: Path, threads: int | None = None, variant: str = "int8", processes: int = 1) -> None:
        self._settings, self.processes = (folder, threads, variant), processes
        suffix = ".int8.onnx" if variant == "int8" else ".onnx"
        self.tokenizer = Tokenizer(folder / "vocab.txt")
        self._models = {
            n: _Model(folder / f"{n}{suffix}", threads) for n in ("retriever", "reranker", "sentiment") if (folder / f"{n}{suffix}").exists()
        }

    def tokens(self, texts: Sequence[str], limit: int = DOCUMENT_TOKENS) -> NDArray[np.uint16]:
        return self.tokenizer.encode(texts, limit)[0].astype(np.uint16)

    def _share(self, method: str, parts: Sequence[tuple[Any, ...]]) -> list[Any]:
        """Calls a method for each part in other processes. On a big or busy machine, several small sessions together are
        many times faster than one that uses all threads."""
        with ProcessPoolExecutor(self.processes) as pool:
            return list(pool.map(_call, [(self._settings, method, p) for p in parts]))

    def _run(self, name: str, tokens: Tokens, batch: int = 32) -> NDArray[np.float32]:
        """The output of a model for each text."""
        if self.processes > 1 and len(tokens) >= 10_000:
            order = np.argsort((tokens != 0).sum(1), kind="stable")
            parts = [order[i :: self.processes * 4] for i in range(self.processes * 4)]
            found = self._share("_run", [(name, tokens[p]) for p in parts])
        else:
            parts = list(_batches((tokens != 0).sum(1), batch))
            found = [self._models[name].run(single(tokens[rows])) for rows in parts]
        out = np.zeros((len(tokens), found[0].shape[1] if found else 1), np.float32)
        for rows, part in zip(parts, found, strict=True):
            out[rows] = part
        return out

    def vectors(self, tokens: Tokens) -> NDArray[np.float32]:
        """A unit vector for each text."""
        return self._run("retriever", tokens)

    def tone(self, tokens: Tokens) -> NDArray[np.float32]:
        """P(negative), P(neutral) and P(positive) for each text."""
        return self._run("sentiment", tokens)

    def relevance(self, question: Tokens, documents: Tokens, batch: int = 16) -> NDArray[np.float32]:
        """How well each document answers the question."""
        out = np.zeros(len(documents), np.float32)
        for rows in _batches((documents != 0).sum(1), batch):
            out[rows] = self._models["reranker"].run(*paired(question, documents[rows]))[:, 0]
        return out

    def relevances(self, questions: Tokens, documents: Sequence[Tokens]) -> list[NDArray[np.float32]]:
        """The same for many questions, each with its own documents."""
        if self.processes == 1:
            return [self.relevance(q, d) for q, d in zip(questions, documents, strict=True)]
        n = 4 * self.processes
        out: list[NDArray[np.float32]] = [np.zeros(0, np.float32)] * len(questions)
        for i, part in enumerate(self._share("relevances", [(questions[i::n], documents[i::n]) for i in range(n)])):
            out[i::n] = part
        return out


def _call(work: tuple[tuple[Path, int | None, str], str, tuple[Any, ...]]) -> Any:
    settings, method, arguments = work
    return getattr(Models(*settings), method)(*arguments)
