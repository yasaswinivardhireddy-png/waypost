"""Public models and datasets, pinned to exact revisions."""

from __future__ import annotations

import zipfile
from pathlib import Path

import httpx

_HUB = "https://huggingface.co/{repository}/resolve/{revision}/{file}"
_RAW = "https://raw.githubusercontent.com/{repository}/{revision}/{file}"

# Base models. The first two were trained on MS MARCO only, so they have never seen the benchmark's forums. The popular
# all-MiniLM-L6-v2 is left out on purpose: its training data includes duplicate questions from every Stack Exchange site.
MODELS = {
    "retriever": ("sentence-transformers/msmarco-MiniLM-L6-v3", "fea93b3df3924e5649a4e322c345f951239d2c13"),
    "reranker": ("cross-encoder/ms-marco-MiniLM-L6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a"),
    # The safetensors file comes from Hugging Face's own conversion, which is an open pull request.
    "sentiment": ("microsoft/MiniLM-L12-H384-uncased", "9a201d7b3ebebc5feabf9fbb4b3a4ec5d3f2440d"),
}
TWEETEVAL = ("cardiffnlp/tweeteval", "4fbd22cd78421f05b1ecdb4fc5725bc7a7bd8f66")
STACK_OVERFLOW = ("collab-uniba/Senti4SD", "8a3467e9e8dbaa0af9343862aadc83a56a4668bc")
EQUITY_CORPUS = "https://saifmohammad.com/WebDocs/EEC/Equity-Evaluation-Corpus.zip"


def fetch(url: str, path: Path) -> Path:
    """Downloads a file unless it is already there. An interrupted download leaves nothing behind."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".partial")
        with httpx.stream("GET", url, follow_redirects=True, timeout=120) as response, open(partial, "wb") as f:
            response.raise_for_status()
            for chunk in response.iter_bytes(1 << 20):
                f.write(chunk)
        partial.replace(path)
    return path


def model(name: str, folder: Path) -> Path:
    repository, revision = MODELS[name]
    for file in ("config.json", "vocab.txt", "model.safetensors"):
        fetch(_HUB.format(repository=repository, revision=revision, file=file), folder / name / file)
    return folder / name


def tweets(folder: Path) -> Path:
    """TweetEval's sentiment task (Barbieri et al. 2020): text and label files for train, val and test."""
    for split in ("train", "val", "test"):
        for kind in ("text", "labels"):
            file = f"datasets/sentiment/{split}_{kind}.txt"
            fetch(_RAW.format(repository=TWEETEVAL[0], revision=TWEETEVAL[1], file=file), folder / "tweeteval" / f"{split}_{kind}.txt")
    return folder / "tweeteval"


def stack_overflow(folder: Path) -> Path:
    """Stack Overflow posts labelled for sentiment (Calefato et al. 2018), with the authors' split."""
    source = "Senti4SD_GoldStandard_and_DSM/Senti4SD_Train_Test_Partitions/{}itemPOLARITY.csv"
    for split, count in (("train", "train3098"), ("test", "test1326")):
        url = _RAW.format(repository=STACK_OVERFLOW[0], revision=STACK_OVERFLOW[1], file=source.format(count))
        fetch(url, folder / "stack_overflow" / f"{split}.csv")
    return folder / "stack_overflow"


def equity_corpus(folder: Path) -> Path:
    """The Equity Evaluation Corpus (Kiritchenko and Mohammad 2018). Its terms do not allow redistribution."""
    path = folder / "equity.csv"
    if not path.exists():
        with zipfile.ZipFile(fetch(EQUITY_CORPUS, folder / "equity.zip")) as archive:
            path.write_bytes(archive.read("Equity-Evaluation-Corpus/Equity-Evaluation-Corpus.csv"))
    return path
