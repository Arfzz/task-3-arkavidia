"""Shared constants, paths, seeds, and exact character vocabulary."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

SEED = 42
N_FOLDS = 5
EXPECTED_TEST_QUERIES = 4700
LB_WEIGHT_T = 4250.0 / 4700.0
LB_WEIGHT_TR = 450.0 / 4700.0

INPUT_ALPHABET = "aeiouptkbdgmnslrwyh"
OUTPUT_ALPHABET = "abcdefghijklmnopqrstuvwxyz"
VOWELS = frozenset("aeiou")
CONSONANTS = frozenset(c for c in OUTPUT_ALPHABET if c not in VOWELS)

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = ROOT_DIR / "Data"
CACHE_DIR = ROOT_DIR / "cache"
SPLITS_DIR = CACHE_DIR / "splits"
FEATURES_DIR = CACHE_DIR / "features"
PREDS_DIR = CACHE_DIR / "preds"
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"
SUBMISSIONS_DIR = ROOT_DIR / "submissions"

SPECIAL_TOKENS = [
    "<PAD>",
    "<BOS>",
    "<EOS>",
    "<SUP>",
    "<IO>",
    "<QRY>",
    "<MODE_LAST>",
    "<MODE_FULL>",
]


class CharVocab:
    """Exact 35-token character vocabulary covering special tags, space, and a-z."""

    def __init__(self) -> None:
        self.itos = list(SPECIAL_TOKENS) + [" "] + list(OUTPUT_ALPHABET)
        self.stoi = {tok: idx for idx, tok in enumerate(self.itos)}
        self.pad_id = self.stoi["<PAD>"]
        self.bos_id = self.stoi["<BOS>"]
        self.eos_id = self.stoi["<EOS>"]
        self.sup_id = self.stoi["<SUP>"]
        self.io_id = self.stoi["<IO>"]
        self.qry_id = self.stoi["<QRY>"]
        self.mode_last_id = self.stoi["<MODE_LAST>"]
        self.mode_full_id = self.stoi["<MODE_FULL>"]
        self.space_id = self.stoi[" "]
        self.vocab_size = len(self.itos)

    def encode_text(self, text: str) -> list[int]:
        return [self.stoi[ch] for ch in text if ch in self.stoi]

    def decode_ids(self, ids: list[int], stop_at_eos: bool = True) -> str:
        out: list[str] = []
        for idx in ids:
            if idx == self.eos_id and stop_at_eos:
                break
            if idx < len(SPECIAL_TOKENS):
                continue
            out.append(self.itos[idx])
        return "".join(out)

    def encode_episode_src(
        self,
        supports: list[tuple[str, str]],
        query_input: str,
        mode: str = "last_word",
        max_len: int = 2048,
    ) -> list[int]:
        mode_tok = self.mode_last_id if mode == "last_word" else self.mode_full_id
        ids: list[int] = [mode_tok]
        for s_in, s_out in supports:
            ids.append(self.sup_id)
            in_words = s_in.split()
            out_words = s_out.split()
            # Align each input word adjacent to its cipher output since spaces never change.
            for w_idx, (iw, ow) in enumerate(zip(in_words, out_words)):
                if w_idx > 0:
                    ids.append(self.space_id)
                ids.extend(self.encode_text(iw))
                ids.append(self.io_id)
                ids.extend(self.encode_text(ow))
        query_tail = [self.qry_id] + self.encode_text(query_input) + [self.eos_id]
        # Keep the query suffix intact if an unusually long episode approaches max_len.
        if len(ids) + len(query_tail) > max_len:
            keep = max_len - len(query_tail)
            ids = ids[: max(1, keep)]
        return ids + query_tail

    def encode_target(self, target_text: str) -> list[int]:
        return [self.bos_id] + self.encode_text(target_text) + [self.eos_id]


VOCAB = CharVocab()


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def ensure_dirs() -> None:
    for d in (SPLITS_DIR, FEATURES_DIR, PREDS_DIR, CHECKPOINTS_DIR, SUBMISSIONS_DIR):
        d.mkdir(parents=True, exist_ok=True)
