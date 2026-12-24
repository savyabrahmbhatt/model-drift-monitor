"""Bank marketing calls, 2008 to 2010, in the order they were made."""

import hashlib
import json
import urllib.request
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

URL = (
    "https://huggingface.co/datasets/cestwc/bank-marketing-additional/resolve/main/"
    "data/train-00000-of-00001-da4180af348d4239.parquet"
)
SHA256 = "fa6136a430f25676933a979f62f59de83c55b62963c422264a4f119bceb78a7b"
CACHE = Path(".data") / "bank.parquet"
TARGET = "y"
# Call length is only known after the call, when the answer is known too.
LEAKS_THE_ANSWER = "duration"


def download() -> Path:
    if not CACHE.exists():
        CACHE.parent.mkdir(exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != SHA256:
            raise RuntimeError("The downloaded file is not the one this project was tested with")
        CACHE.write_bytes(content)
    return CACHE


def load() -> pd.DataFrame:
    """Calls in time order. Category codes become their names."""
    path = download()
    frame = pd.read_parquet(path)
    info = json.loads(pq.read_schema(path).metadata[b"huggingface"])["info"]["features"]
    for column, feature in info.items():
        if feature["_type"] == "ClassLabel" and column != TARGET:
            frame[column] = pd.Categorical.from_codes(frame[column], feature["names"])
    return frame.drop(columns=LEAKS_THE_ANSWER)
