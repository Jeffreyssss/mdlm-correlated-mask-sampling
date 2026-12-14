"""Deterministic, unpadded GPT-2 token blocks for both model families."""
import hashlib
import random
import re
from pathlib import Path

import numpy as np

WIKITEXT = ("Salesforce/wikitext", "wikitext-103-raw-v1")
WIKITEXT_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
HEADING = re.compile(r"\s*= (?![= ])[^=\n]+ =\s*")
# WikiText has no calibration split. Every tenth upstream train article is
# reserved for it and never offered to the train split.
CALIBRATION_EVERY = 10


def reserved_for_calibration(index):
    return index % CALIBRATION_EVERY == CALIBRATION_EVERY - 1


def article_ranges(lines):
    """Row ranges [start, end) of the text below each top-level article heading."""
    ranges, start, count = [], None, 0
    for count, line in enumerate(lines, 1):
        if HEADING.fullmatch(line):
            if start is not None:
                ranges.append((start, count - 1))
            start = count
    if start is not None:
        ranges.append((start, count))
    return ranges


def wikitext_documents(dataset, splits):
    """Map each requested split to (article index, text loader) pairs.

    Articles are located by one streaming pass over the rows and read on
    demand, so the upstream train split is never held in memory as text.
    """
    scanned, documents = {}, {}
    for split in splits:
        source = "train" if split == "calibration" else split
        if source not in dataset:
            raise ValueError(f"WikiText has no {split} split")
        if source not in scanned:
            table = dataset[source]
            lines = (line for batch in table.iter(batch_size=50_000) for line in batch["text"])
            scanned[source] = table, article_ranges(lines)
        table, ranges = scanned[source]
        documents[split] = [
            (index, lambda table=table, start=start, end=end: "\n".join(table[start:end]["text"]))
            for index, (start, end) in enumerate(ranges)
            if source != "train" or reserved_for_calibration(index) == (split == "calibration")
        ]
    return documents


def spread_blocks(documents, tokenize, length, limit, rng, seen_documents, seen_blocks, strict):
    """Select blocks round-robin over shuffled documents.

    Each pass takes one unused, randomly positioned block from every document
    that still has one, so records cover as many documents as possible. The
    selection for a smaller limit is a prefix of the selection for a larger one.
    """
    order = list(documents)
    rng.shuffle(order)
    blocks, groups, pools = [], [], {}
    while order and len(blocks) < limit:
        unfinished = []
        for group, load in order:
            if len(blocks) == limit:
                break
            if group not in pools:
                text = load()
                # Tokenize separately so a private record never crosses a document boundary.
                tokens = np.asarray(tokenize(text), dtype=np.int32)
                offsets = list(range(0, len(tokens) - length + 1, length))
                rng.shuffle(offsets)
                if offsets:
                    digest = hashlib.sha256(" ".join(text.split()).encode()).digest()
                    if digest in seen_documents:
                        if strict:
                            raise ValueError("Repeated document across the supplied splits")
                        offsets = []
                    seen_documents.add(digest)
                pools[group] = tokens, offsets
            tokens, offsets = pools[group]
            while offsets:
                offset = offsets.pop()
                block = tuple(tokens[offset:offset + length].tolist())
                if block not in seen_blocks:
                    seen_blocks.add(block)
                    blocks.append(block)
                    groups.append(group)
                    break
            if offsets:
                unfinished.append((group, load))
            else:
                pools[group] = None, offsets
        order = unfinished
    return blocks, groups


def load_splits(tokenizer, root, length, counts, seed, with_groups=False):
    if root is None:
        from datasets import load_dataset

        documents = wikitext_documents(load_dataset(*WIKITEXT, revision=WIKITEXT_REVISION), counts)
    else:
        root = Path(root)
        documents = {split: [(index, lambda path=path: path.read_text(encoding="utf-8-sig"))
                             for index, path in enumerate(sorted((root / split).glob("*.txt")))]
                     for split in counts}

    def tokenize(text):
        return tokenizer(text, add_special_tokens=False, verbose=False).input_ids

    seen_documents, seen_blocks = set(), set()
    result, split_groups = {}, {}
    for split, limit in counts.items():
        blocks, groups = spread_blocks(documents[split], tokenize, length, limit,
                                       random.Random(f"{seed}/{split}"), seen_documents, seen_blocks,
                                       strict=root is not None)
        if len(blocks) != limit:
            raise ValueError(f"{split} supplied {len(blocks)} unique blocks, expected {limit}")
        result[split] = blocks
        split_groups[split] = groups
    return (result, split_groups) if with_groups else result
