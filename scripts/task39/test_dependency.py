"""Only the X0 reference gates evaluation. The new material release gets distinct P3 tickets."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch,Mock
import after38
import queue39


class Dependencies(unittest.TestCase):
    def test_eval_waits_for_x0_reference_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/"X0"
            folder.mkdir()
            self.assertFalse(after38.x0_ready(folder))
            (folder/"done.json").write_text('{"epoch":10}')
            (folder/"evaluated.ok").touch()
            self.assertFalse(after38.x0_ready(folder))
            (folder/"heldout_retrieval.json").write_text("{}")
            self.assertTrue(after38.x0_ready(folder))

    def test_new_jobs_have_no_prior_material_dependency(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"queue/jobs").mkdir(parents=True)
            def submit(job):
                path=root/"queue/jobs"/(job["id"]+".json")
                path.write_text(json.dumps(job))
                return path
            with patch.object(queue39,"ROOT",root),patch.object(queue39,"RUN",root/"runs/task39"),\
                 patch.dict(sys.modules,submit=Mock(submit=submit)),patch.object(sys,"path",sys.path.copy()):
                pending=queue39.register("K1","train",4608,queue39.RUN/"s45_budget_verification.pending")
                self.assertEqual(pending["priority"],"P3")
                self.assertNotIn("task38",pending["requires_file"])
                job=queue39.register("K1","train",3840,None)
                self.assertEqual(json.loads((root/"queue/jobs"/(job["id"]+".json")).read_text()),job)
                self.assertEqual(job["id"],"t39-s45-train-K1")
                self.assertEqual(job["priority"],"P3")
                self.assertIsNone(job["requires_file"])


if __name__=="__main__":
    unittest.main()
