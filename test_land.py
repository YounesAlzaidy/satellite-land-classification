import tempfile
import unittest
from pathlib import Path
from land import CLASSES, split_files

class SplitTests(unittest.TestCase):
    def test_reproducible_disjoint_stratified_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in CLASSES:
                folder = root / name
                folder.mkdir()
                for i in range(20):
                    (folder / f"{i}.jpg").touch()
            groups = split_files(root, 42)
            self.assertEqual(groups, split_files(root, 42))
            self.assertEqual([len(g) for g in groups], [28, 6, 6])
            paths = [{p for p, _ in group} for group in groups]
            self.assertFalse(paths[0] & paths[1] or paths[0] & paths[2] or paths[1] & paths[2])
            self.assertEqual([sum(y == 1 for _, y in g) for g in groups], [14, 3, 3])
