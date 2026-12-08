import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fcfoundation.paths import data_root, source_file, verify_probe_index


class RootBindingTests(unittest.TestCase):
    def test_school_and_target_roots(self):
        with patch.dict(os.environ, {"FC_DATA_ROOT": ""}):
            self.assertEqual(data_root(), Path(".."))
            self.assertEqual(source_file("probe436/a.npy"), Path("probe436/a.npy"))
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"FC_DATA_ROOT": tmp}):
            root=Path(tmp).resolve()
            self.assertEqual(source_file("probe436/a.npy"), root/"probe436/a.npy")
            with self.assertRaises(ValueError):
                source_file("../outside")

    def test_subset_is_bound_to_both_digests(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"FC_DATA_ROOT":tmp}):
            prior=Path(tmp)/"abide_fusion_people5_20261111"
            prior.mkdir()
            path=prior/"folds.private.json"
            path.write_text("selected")
            actual=hashlib.sha256(path.read_bytes()).hexdigest()
            verify_probe_index(path, prior, "split_sha256", actual)
            with self.assertRaises(ValueError):
                verify_probe_index(path, prior, "split_sha256", "original")
            (prior/"subset_receipt.json").write_text(json.dumps({"split_sha256":["original",actual]}))
            verify_probe_index(path, prior, "split_sha256", "original")
            path.write_text("changed")
            with self.assertRaises(ValueError):
                verify_probe_index(path, prior, "split_sha256", "original")
