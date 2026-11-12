"""A reproducible word tokenizer fitted exclusively on training captions.

This deliberately avoids downloading a captioner/tokenizer fitted on UCA. The
vocabulary itself can otherwise leak information from held-out references.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from typing import Iterable


class WordTokenizer:
    pad_id = 0
    bos_id = 1
    eos_id = 2
    unk_id = 3
    SPECIAL_TOKENS = ("<pad>", "<bos>", "<eos>", "<unk>")
    FORMAT_VERSION = 1

    def __init__(self, vocabulary: list[str], fit_metadata: dict | None = None):
        if vocabulary[:4] != list(self.SPECIAL_TOKENS):
            raise ValueError("Vocabulary must begin with pad, bos, eos and unk.")
        if len(set(vocabulary)) != len(vocabulary):
            raise ValueError("Vocabulary contains duplicate entries.")
        self.vocabulary = list(vocabulary)
        self.token_to_id = {word: index for index, word in enumerate(vocabulary)}
        self.fit_metadata = dict(fit_metadata or {})

    @staticmethod
    def tokenize(text: str) -> list[str]:
        # Preserve numbers and punctuation, and keep apostrophes within words.
        return re.findall(r"\w+(?:['’]\w+)*|[^\w\s]", text.lower(), flags=re.UNICODE)

    @classmethod
    def build(
        cls, captions: list[str], min_frequency: int = 2, max_vocab_size: int = 12000
    ) -> "WordTokenizer":
        if min_frequency < 1 or max_vocab_size < 4:
            raise ValueError("Invalid vocabulary limits.")
        if not captions or any(not isinstance(text, str) for text in captions):
            raise ValueError("Supply a nonempty list of training caption strings.")
        counts = Counter(token for text in captions for token in cls.tokenize(text))
        words = [
            token for token, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
            if count >= min_frequency and token not in cls.SPECIAL_TOKENS
        ][:max_vocab_size - 4]
        # A JSON sequence digest is unambiguous even when captions contain newlines.
        source_sha256 = hashlib.sha256(
            json.dumps(captions, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        metadata = {
            "fit_split": "train",
            "training_caption_count": len(captions),
            "training_captions_sha256": source_sha256,
            "min_frequency": min_frequency,
            "max_vocab_size": max_vocab_size,
            "normalization": "lowercase_unicode_word_apostrophe_and_punctuation_v1",
        }
        return cls(list(cls.SPECIAL_TOKENS) + words, metadata)

    @property
    def vocab_size(self) -> int:
        return len(self.vocabulary)

    def encode(self, text: str, max_length: int) -> list[int]:
        if max_length < 2:
            raise ValueError("max_length must leave room for both BOS and EOS.")
        content = [self.token_to_id.get(token, self.unk_id) for token in self.tokenize(text)]
        ids = [self.bos_id] + content[:max_length - 2] + [self.eos_id]
        return ids + [self.pad_id] * (max_length - len(ids))

    def decode(self, ids: Iterable[int]) -> str:
        words = []
        for value in ids:
            index = int(value)
            if index == self.eos_id:
                break
            if index in (self.pad_id, self.bos_id):
                continue
            words.append(self.vocabulary[index] if 0 <= index < self.vocab_size else "<unk>")
        sentence = " ".join(words)
        sentence = re.sub(r"\s+([.,!?;:%\)\]])", r"\1", sentence)
        sentence = re.sub(r"([\(\[])\s+", r"\1", sentence)
        return sentence

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": self.FORMAT_VERSION,
            "vocabulary": self.vocabulary,
            "fit_metadata": self.fit_metadata,
        }
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> "WordTokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format_version") != cls.FORMAT_VERSION:
            raise ValueError("Unsupported tokenizer format.")
        metadata = payload.get("fit_metadata", {})
        if metadata.get("fit_split") != "train":
            raise ValueError("Tokenizer must record training-only vocabulary fitting.")
        return cls(payload["vocabulary"], metadata)
