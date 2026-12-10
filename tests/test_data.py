import tempfile
import types
import unittest
from collections import Counter
from pathlib import Path

from datasets import Dataset

from src.data import CALIBRATION_EVERY, article_ranges, load_splits, wikitext_documents


def words(text, **_):
    """Stand-in tokenizer: whitespace-separated integers are the token ids."""
    return types.SimpleNamespace(input_ids=[int(word) for word in text.split()])


def corpus(root, documents):
    for split, texts in documents.items():
        (root / split).mkdir()
        for index, tokens in enumerate(texts):
            (root / split / f"{index:03d}.txt").write_text(" ".join(map(str, tokens)))


class DataTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_records_spread_across_documents(self):
        corpus(self.root, {"test": [range(1000 * d, 1000 * d + 40) for d in range(6)]})
        for limit, most in ((6, 1), (9, 2), (60, 10)):
            blocks, groups = load_splits(words, self.root, 4, {"test": limit}, 0, with_groups=True)
            counts = Counter(groups["test"])
            self.assertEqual(len(counts), 6)
            self.assertEqual(max(counts.values()), most)
            self.assertEqual(len(set(blocks["test"])), limit)
            for block, group in zip(blocks["test"], groups["test"]):
                self.assertEqual(block[0] // 1000, group)
                self.assertEqual(block[0] % 4, 0)

    def test_selection_is_deterministic_and_nested(self):
        corpus(self.root, {"test": [range(1000 * d, 1000 * d + 40) for d in range(6)]})
        first = load_splits(words, self.root, 4, {"test": 20}, 3)["test"]
        self.assertEqual(first, load_splits(words, self.root, 4, {"test": 20}, 3)["test"])
        self.assertEqual(first[:7], load_splits(words, self.root, 4, {"test": 7}, 3)["test"])
        self.assertNotEqual(first, load_splits(words, self.root, 4, {"test": 20}, 4)["test"])

    def test_blocks_are_unique_across_splits(self):
        shared = [7, 7, 7, 7]
        corpus(self.root, {"train": [shared + list(range(100, 108))],
                           "test": [list(range(200, 204)) + shared + list(range(204, 208))]})
        data = load_splits(words, self.root, 4, {"train": 3, "test": 2}, 0)
        self.assertIn(tuple(shared), data["train"])
        self.assertNotIn(tuple(shared), data["test"])
        with self.assertRaisesRegex(ValueError, "unique blocks"):
            load_splits(words, self.root, 4, {"train": 3, "test": 3}, 0)

    def test_repeated_document_is_rejected(self):
        corpus(self.root, {"train": [range(8)], "test": [range(8)]})
        with self.assertRaisesRegex(ValueError, "Repeated document"):
            load_splits(words, self.root, 4, {"train": 1, "test": 1}, 0)

    def test_article_ranges(self):
        rows = ["", " = First = \n", "", " a \n", " = = Section = = \n", " b \n",
                " = Second = \n", " = Third = \n", " c \n"]
        self.assertEqual(article_ranges(rows), [(2, 6), (7, 7), (8, 9)])
        self.assertEqual(article_ranges([" no heading \n"]), [])

    def test_wikitext_calibration_is_disjoint_from_train(self):
        rows = [row for index in range(25) for row in (f" = Title {index} = \n", f" body {index} \n")]
        dataset = {split: Dataset.from_dict({"text": rows}) for split in ("train", "validation", "test")}
        documents = wikitext_documents(dataset, ["train", "calibration", "test"])
        groups = {split: [index for index, _ in pairs] for split, pairs in documents.items()}
        self.assertEqual(groups["calibration"], [CALIBRATION_EVERY - 1, 2 * CALIBRATION_EVERY - 1])
        self.assertEqual(sorted(groups["train"] + groups["calibration"]), list(range(25)))
        self.assertEqual(groups["test"], list(range(25)))
        self.assertEqual([load() for _, load in documents["calibration"]], [" body 9 \n", " body 19 \n"])
        with self.assertRaisesRegex(ValueError, "no dev split"):
            wikitext_documents(dataset, ["dev"])


if __name__ == "__main__":
    unittest.main()
