"""Runs the exported models with ONNX Runtime. Serving needs neither PyTorch nor a tokenizer library."""

from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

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

    def _run(self, name: str, tokens: Tokens, batch: int) -> NDArray[np.float32]:
        out: NDArray[np.float32] | None = None
        for rows in _batches((tokens != 0).sum(1), batch):
            part = self._models[name].run(single(tokens[rows]))
            if out is None:
                out = np.zeros((len(tokens), part.shape[1]), np.float32)
            out[rows] = part
        return out if out is not None else np.zeros((0, 1), np.float32)

    def vectors(self, tokens: Tokens, batch: int = 32) -> NDArray[np.float32]:
        """Unit vectors. Large collections are shared between processes: on a big or busy machine, several small models
        together are many times faster than one that uses all threads."""
        if self.processes == 1 or len(tokens) < 10_000:
            return self._run("retriever", tokens, batch)
        order = np.argsort((tokens != 0).sum(1), kind="stable")
        parts = [order[i :: self.processes * 4] for i in range(self.processes * 4)]
        with ProcessPoolExecutor(self.processes) as pool:
            found = list(pool.map(_vectors_in_a_process, [(self._settings, tokens[p], batch) for p in parts]))
        out = np.zeros((len(tokens), found[0].shape[1]), np.float32)
        for rows, vectors in zip(parts, found, strict=True):
            out[rows] = vectors
        return out

    def tone(self, tokens: Tokens, batch: int = 32) -> NDArray[np.float32]:
        """P(negative), P(neutral) and P(positive) for each text."""
        return self._run("sentiment", tokens, batch)

    def relevance(self, question: Tokens, documents: Tokens, batch: int = 16) -> NDArray[np.float32]:
        """How well each document answers the question."""
        out = np.zeros(len(documents), np.float32)
        for rows in _batches((documents != 0).sum(1), batch):
            out[rows] = self._models["reranker"].run(*paired(question, documents[rows]))[:, 0]
        return out


def _vectors_in_a_process(work: tuple[tuple[Path, int | None, str], Tokens, int]) -> NDArray[np.float32]:
    settings, tokens, batch = work
    return Models(*settings).vectors(tokens, batch)
