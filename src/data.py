"""Deterministic, unpadded GPT-2 token blocks for both model families."""
from pathlib import Path
import hashlib


def load_splits(tokenizer, root, length, counts, seed, with_groups=False):
    import random
    import re

    if root is None:
        from datasets import load_dataset

        dataset = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1",
                               revision="b08601e04326c79dfdd32d625aee71d232d685c3")
        documents = {k: [("\n".join(dataset[k]["text"]), None)] for k in counts}
    else:
        root = Path(root)
        documents = {k: [(p.read_text(encoding="utf-8-sig"), p)
                         for p in sorted((root / k).glob("*.txt"))] for k in counts}
    seen_documents, seen_blocks = set(), set()
    result, split_groups = {}, {}
    for split, limit in counts.items():
        blocks, groups = [], []
        unit_index = 0
        files = documents[split]
        random.Random(seed).shuffle(files)
        for text, _ in files:
            digest = hashlib.sha256(" ".join(text.split()).encode()).digest()
            if digest in seen_documents:
                raise ValueError("Repeated document across the supplied splits")
            seen_documents.add(digest)
            # Tokenize separately so a private record never crosses a document boundary.
            units = [text] if root is not None else re.split(r"(?m)^\s*= (?![= ])[^=\n]+ =\s*$",text)
            for unit in units:
                unit_index += 1
                tokens = tokenizer(unit, add_special_tokens=False, verbose=False).input_ids
                for offset in range(0, len(tokens) - length + 1, length):
                    block = tuple(tokens[offset:offset + length])
                    if block not in seen_blocks:
                        seen_blocks.add(block)
                        blocks.append(block)
                        groups.append(unit_index)
                    if len(blocks) == limit:
                        break
                if len(blocks) == limit:
                    break
            if len(blocks) == limit:
                break
        if len(blocks) != limit:
            raise ValueError(f"{split} supplied {len(blocks)} unique blocks, expected {limit}")
        result[split] = blocks
        split_groups[split] = groups
    return (result, split_groups) if with_groups else result
