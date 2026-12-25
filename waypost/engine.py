"""Python interface to the C++ engine.

Calls go through ctypes, which releases the interpreter lock, so searches from several threads run in parallel.
"""

from __future__ import annotations

import ctypes as c
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

U32_MAX = 0xFFFFFFFF
THREADS = os.cpu_count() or 1
Ids = NDArray[np.uint32]
Floats = NDArray[np.float32]


class EngineError(RuntimeError):
    """Raised when the engine reports a failure."""


class Results(NamedTuple):
    """Hits of a batch of queries. Row i holds counts[i] hits, best first; the rest of the row is unused."""

    ids: Ids
    scores: Floats
    counts: Ids


def _find_library() -> Path:
    name = "waypost_engine.dll" if sys.platform == "win32" else "libwaypost_engine.dylib" if sys.platform == "darwin" else "libwaypost_engine.so"
    here = Path(__file__).resolve().parent
    candidates = [here / name, here.parent / "build" / "bin" / name]
    if chosen := os.environ.get("WAYPOST_ENGINE"):
        candidates.insert(0, Path(chosen))
    for path in candidates:
        if path.exists():
            return path
    raise EngineError(f"{name} was not found. Build it with: cmake -B build && cmake --build build")


def _load() -> c.CDLL:
    lib = c.CDLL(str(_find_library()))
    ptr, size, u32, u64, f32, uint, text = c.c_void_p, c.c_size_t, c.c_uint32, c.c_uint64, c.c_float, c.c_uint, c.c_char_p
    signatures: dict[str, tuple[Any, list[Any]]] = {
        "wp_last_error": (text, []),
        "wp_tokenizer_new": (ptr, [text, size]),
        "wp_tokenizer_free": (None, [ptr]),
        "wp_tokenizer_encode": (c.c_int, [ptr, text, ptr, size, size, uint, ptr, ptr]),
        "wp_analyze": (c.c_int64, [text, size, ptr, size]),
        "wp_index_build": (ptr, [text, ptr, size, f32, f32, uint]),
        "wp_index_load": (ptr, [text]),
        "wp_index_save": (c.c_int, [ptr, text]),
        "wp_index_free": (None, [ptr]),
        "wp_index_stats": (None, [ptr, ptr]),
        "wp_index_search": (c.c_int, [ptr, text, ptr, size, size, u32, u32, c.c_int, uint, ptr, ptr, ptr, ptr]),
        "wp_index_score": (c.c_int, [ptr, text, size, ptr, size, ptr]),
        "wp_index_explain": (c.c_int64, [ptr, text, size, u32, ptr, size]),
        "wp_vectors_build": (ptr, [ptr, size, size, uint, uint, uint]),
        "wp_vectors_load": (ptr, [text]),
        "wp_vectors_save": (c.c_int, [ptr, text]),
        "wp_vectors_free": (None, [ptr]),
        "wp_vectors_stats": (None, [ptr, ptr]),
        "wp_vectors_search": (c.c_int, [ptr, ptr, size, size, size, u32, u32, uint, ptr, ptr, ptr]),
        "wp_vectors_score": (c.c_int, [ptr, ptr, ptr, size, ptr]),
        "wp_graph_new": (ptr, [u32, size, ptr, ptr, ptr]),
        "wp_graph_free": (None, [ptr]),
        "wp_graph_personalized": (c.c_int64, [ptr, ptr, ptr, size, f32, f32, size, u32, u32, ptr, ptr, c.POINTER(u64)]),
        "wp_graph_pagerank": (c.c_int, [ptr, ptr, c.c_double, c.c_int, ptr]),
    }
    for name, (result, arguments) in signatures.items():
        function = getattr(lib, name)
        function.restype, function.argtypes = result, arguments
    return lib


_lib = _load()


def _check(result: Any) -> Any:
    if result is None or (isinstance(result, int) and result < 0):
        raise EngineError(_lib.wp_last_error().decode("utf-8", "replace"))
    return result


def _pack(texts: Sequence[str]) -> tuple[bytes, NDArray[np.uint64]]:
    encoded = [t.encode("utf-8", "replace") for t in texts]
    offsets = np.zeros(len(encoded) + 1, np.uint64)
    np.cumsum([len(e) for e in encoded], out=offsets[1:], dtype=np.uint64)
    return b"".join(encoded), offsets


def _text(call: Any, *arguments: Any) -> str:
    """Calls a function that writes text into a buffer, growing the buffer when it is too small."""
    capacity = 4096
    while True:
        buffer = c.create_string_buffer(capacity)
        needed = _check(call(*arguments, buffer, capacity))
        if needed <= capacity:
            return buffer.raw[:needed].decode("utf-8", "replace")
        capacity = needed


def analyze(text: str) -> list[str]:
    """Index terms of a text: Unicode words, lower-cased, without stopwords, stemmed."""
    data = text.encode("utf-8", "replace")
    return _text(_lib.wp_analyze, data, len(data)).split("\n")[:-1]


class _Handle:
    """Owns an object that lives in the engine."""

    _free: str

    def __init__(self, handle: int | None) -> None:
        self._handle = _check(handle)

    def __del__(self) -> None:
        if handle := getattr(self, "_handle", None):
            getattr(_lib, self._free)(handle)


class Tokenizer(_Handle):
    """BERT's uncased WordPiece tokenizer. Gives the same ids as Hugging Face's, without [CLS] and [SEP]."""

    _free = "wp_tokenizer_free"

    def __init__(self, vocabulary: str | Path) -> None:
        data = Path(vocabulary).read_bytes()
        super().__init__(_lib.wp_tokenizer_new(data, len(data)))

    def encode(self, texts: Sequence[str], max_tokens: int, threads: int = THREADS) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
        """Token ids, padded with 0 to max_tokens, and the number of tokens of each text."""
        data, offsets = _pack(texts)
        ids = np.zeros((len(texts), max_tokens), np.int32)
        lengths = np.zeros(len(texts), np.int32)
        out = ids.ctypes.data, lengths.ctypes.data
        _check(_lib.wp_tokenizer_encode(self._handle, data, offsets.ctypes.data, len(texts), max_tokens, threads, *out))
        return ids, lengths


class TextIndex(_Handle):
    """Inverted index with BM25 ranking."""

    _free = "wp_index_free"

    @classmethod
    def build(cls, texts: Sequence[str], k1: float = 0.9, b: float = 0.4, threads: int = THREADS) -> TextIndex:
        data, offsets = _pack(texts)
        return cls(_lib.wp_index_build(data, offsets.ctypes.data, len(texts), k1, b, threads))

    @classmethod
    def load(cls, path: str | Path) -> TextIndex:
        return cls(_lib.wp_index_load(str(path).encode()))

    def save(self, path: str | Path) -> None:
        _check(_lib.wp_index_save(self._handle, str(path).encode()))

    def stats(self) -> dict[str, int]:
        out = np.zeros(4, np.uint64)
        _lib.wp_index_stats(self._handle, out.ctypes.data)
        return dict(zip(("documents", "terms", "postings", "bytes"), map(int, out), strict=True))

    def search(
        self,
        queries: Sequence[str],
        k: int,
        low: int = 0,
        high: int = U32_MAX,
        *,
        exhaustive: bool = False,
        threads: int = THREADS,
        read: NDArray[np.uint64] | None = None,
    ) -> Results:
        data, offsets = _pack(queries)
        r = _results(len(queries), k)
        _check(
            _lib.wp_index_search(
                self._handle,
                data,
                offsets.ctypes.data,
                len(queries),
                k,
                low,
                high,
                int(exhaustive),
                threads,
                r.ids.ctypes.data,
                r.scores.ctypes.data,
                r.counts.ctypes.data,
                read.ctypes.data if read is not None else None,
            )
        )
        return r

    def score(self, query: str, ids: Ids) -> Floats:
        """BM25 scores of the given documents."""
        data, i = query.encode("utf-8", "replace"), np.ascontiguousarray(ids, np.uint32)
        out = np.zeros(len(i), np.float32)
        _check(_lib.wp_index_score(self._handle, data, len(data), i.ctypes.data, len(i), out.ctypes.data))
        return out

    def explain(self, query: str, document: int) -> dict[str, float]:
        """How much each query term adds to the document's score."""
        data = query.encode("utf-8", "replace")
        rows = _text(_lib.wp_index_explain, self._handle, data, len(data), document).split("\n")[:-1]
        return {term: float(score) for term, score in (row.split("\t") for row in rows)}


class VectorIndex(_Handle):
    """Nearest neighbors of unit vectors: an HNSW graph over int8 codes, or an exact scan of a range."""

    _free = "wp_vectors_free"

    @classmethod
    def build(cls, vectors: Floats, links: int = 16, build_width: int = 200, threads: int = THREADS) -> VectorIndex:
        v = np.ascontiguousarray(vectors, np.float32)
        return cls(_lib.wp_vectors_build(v.ctypes.data, v.shape[0], v.shape[1], links, build_width, threads))

    @classmethod
    def load(cls, path: str | Path) -> VectorIndex:
        return cls(_lib.wp_vectors_load(str(path).encode()))

    def save(self, path: str | Path) -> None:
        _check(_lib.wp_vectors_save(self._handle, str(path).encode()))

    def stats(self) -> dict[str, int]:
        out = np.zeros(3, np.uint64)
        _lib.wp_vectors_stats(self._handle, out.ctypes.data)
        return dict(zip(("vectors", "dimensions", "bytes"), map(int, out), strict=True))

    def search(self, queries: Floats, k: int, width: int = 100, threads: int = THREADS) -> Results:
        """Approximate search over all vectors. A larger width finds more of the true neighbors and takes longer."""
        return self._search(queries, k, max(width, 1), 0, U32_MAX, threads)

    def scan(self, queries: Floats, k: int, low: int = 0, high: int = U32_MAX, threads: int = THREADS) -> Results:
        """Exact search over ids [low, high)."""
        return self._search(queries, k, 0, low, high, threads)

    def _search(self, queries: Floats, k: int, width: int, low: int, high: int, threads: int) -> Results:
        q = np.ascontiguousarray(queries, np.float32)
        if q.ndim != 2 or q.shape[1] != self.stats()["dimensions"]:
            raise ValueError(f"queries have shape {q.shape}, but the index has {self.stats()['dimensions']} dimensions")
        r = _results(len(q), k)
        _check(
            _lib.wp_vectors_search(
                self._handle, q.ctypes.data, len(q), k, width, low, high, threads, r.ids.ctypes.data, r.scores.ctypes.data, r.counts.ctypes.data
            )
        )
        return r

    def score(self, query: Floats, ids: Ids) -> Floats:
        """Similarity of one query to the given vectors."""
        q, i = np.ascontiguousarray(query, np.float32), np.ascontiguousarray(ids, np.uint32)
        out = np.zeros(len(i), np.float32)
        _check(_lib.wp_vectors_score(self._handle, q.ctypes.data, i.ctypes.data, len(i), out.ctypes.data))
        return out


class Graph(_Handle):
    """Weighted, undirected graph for ranking nodes by personalized PageRank."""

    _free = "wp_graph_free"

    def __init__(self, nodes: int, source: Ids, target: Ids, weights: Floats) -> None:
        a, b, w = np.ascontiguousarray(source, np.uint32), np.ascontiguousarray(target, np.uint32), np.ascontiguousarray(weights, np.float32)
        if not len(a) == len(b) == len(w):
            raise ValueError("every edge needs a source, a target and a weight")
        self.nodes = nodes
        super().__init__(_lib.wp_graph_new(nodes, len(a), a.ctypes.data, b.ctypes.data, w.ctypes.data))

    def personalized(
        self, seeds: Ids, weights: Floats, k: int, low: int = 0, high: int = U32_MAX, restart: float = 0.15, tolerance: float = 1e-6
    ) -> tuple[Ids, Floats]:
        """The k nodes in [low, high) that a random walk restarting at the seeds visits most."""
        s, w = np.ascontiguousarray(seeds, np.uint32), np.ascontiguousarray(weights, np.float32)
        ids, scores, pushes = np.zeros(k, np.uint32), np.zeros(k, np.float32), c.c_uint64()
        n = _check(
            _lib.wp_graph_personalized(
                self._handle,
                s.ctypes.data,
                w.ctypes.data,
                len(s),
                restart,
                tolerance,
                k,
                low,
                high,
                ids.ctypes.data,
                scores.ctypes.data,
                c.byref(pushes),
            )
        )
        return ids[:n], scores[:n]

    def pagerank(self, start: NDArray[np.float64], restart: float = 0.15, iterations: int = 100) -> NDArray[np.float64]:
        """PageRank by power iteration over the whole graph, restarting from the given distribution."""
        s = np.ascontiguousarray(start, np.float64)
        if len(s) != self.nodes:
            raise ValueError("the restart distribution needs one value per node")
        out = np.zeros(self.nodes, np.float64)
        _check(_lib.wp_graph_pagerank(self._handle, s.ctypes.data, restart, iterations, out.ctypes.data))
        return out


def _results(n: int, k: int) -> Results:
    return Results(np.zeros((n, k), np.uint32), np.zeros((n, k), np.float32), np.zeros(n, np.uint32))
