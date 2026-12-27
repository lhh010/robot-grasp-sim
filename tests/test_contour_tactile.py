import copy
import json
import unittest

from robot_grasp.so101 import contour_tactile as c


class ContourTactileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = c.p.cal.load(c.ROOT/"dev/box")
        cls.round_rows = c.p.cal.load(c.ROOT/"dev/cylinder")

    def test_independent(self):
        for table,old in ((c.SEEDS,c.q.SEEDS),(c.DIMS,c.q.DIMS)):
            self.assertTrue(set(table["holdout"]).isdisjoint(table["dev"]))
            self.assertTrue(set(table["holdout"]).isdisjoint(set(old["dev"])|set(old["holdout"])))

    def test_actual_counts_and_reuse(self):
        for shape,rows,n in (("box",self.rows,96),("cylinder",self.round_rows,72)):
            base = c.validate(rows,"dev",shape)
            result = c.geometry(rows,base,"dev")
            self.assertEqual(result["executions"],n)
            self.assertEqual(result["totals"]["aligned"]["strict"],24)
            self.assertEqual(result["changes"]["strict"]["removed"],0)
            self.assertEqual(result["reused_scenes"],8 if shape=="cylinder" else 0)

    def test_original_proposal_required(self):
        rows = self.rows.copy()
        rows[0] = dict(rows[0],axis=None)
        with self.assertRaises(ValueError):
            c.validate(rows,"dev","box")

    def test_corrupted_inputs(self):
        for field in ("depth","candidate","high_steps"):
            rows = self.rows.copy()
            row = rows[0] = copy.deepcopy(rows[0])
            if field=="depth":
                row["depth"] = "AAAA"
            elif field=="candidate":
                row["input"]["candidate"]["yaw_deg"] += .1
            else:
                row["axis"]["values"]["60g_mu1.6"][0]["high_steps"] += 1
            with self.subTest(field=field),self.assertRaises(ValueError):
                c.validate(rows,"dev","box")

    def test_untouched_tactile_weights(self):
        summary = json.loads((c.ROOT/"dev/summary.json").read_bytes())
        self.assertEqual(summary["model_sha256"],c.s.DIGEST)
        self.assertEqual(c.s.frozen()["combined"]["gate"],.01)
        for shape,group in summary["shapes"].items():
            self.assertEqual(group["tactile"]["n"],24)
            self.assertTrue(group["tactile"]["all"]["combined"]["passes_risk_check"])
