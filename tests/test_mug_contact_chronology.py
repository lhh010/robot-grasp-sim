import unittest

from robot_grasp.so101 import mug_contact_chronology as c


class ContactChronologyTests(unittest.TestCase):
    def test_censored_single_sample_is_not_confirmed(self):
        t=c.Streaks()
        t.update(2,{"t":.002},True)
        self.assertEqual(t.rows,[dict(mask=2,first={"t":.002},last={"t":.002},steps=1,
                                      end="damage",confirmed=False,right_censored=True)])

    def test_transitions_recovery_release_are_distinct(self):
        t=c.Streaks()
        t.update(1,{"t":0},False)
        for j in range(10):
            t.update(0,{"t":(j+1)*.002},False)
        t.update(3,{"t":.022},False)
        t.update(2,{"t":.024},False)
        t.close("intentional_release")
        self.assertEqual([r["end"] for r in t.rows],
                         ["contact_transition","regained_bilateral","intentional_release"])
        self.assertEqual([r["confirmed"] for r in t.rows],[False,True,False])

    def test_observer_matches_native_outcome_on_same_platform(self):
        inputs=c.w.r.inputs()
        s=5610110 # old known regression, not a new benchmark sample
        row=[x for x in c.evaluate(("check","mug",(s,),*inputs)) if x["mode"]=="floor46"][0]
        stock=[x for x in c.w.evaluate(("dev","mug",(s,),*inputs,None)) if x["mode"]=="floor_0.46"][0]
        self.assertEqual({k:row[k] for k in ("success","reason","peak_N","seconds","events","strict")},
                         {k:stock[k] for k in ("success","reason","peak_N","seconds","events","strict")})
        self.assertEqual(row["overload"] is not None, "damage" in stock["events"])
        if row["overload"] is not None:
            self.assertTrue(row["overload"]["contacts"])
            self.assertEqual(row["overload"]["t"],stock["events"]["damage"]["t"])

    def test_archived_damage_censors_one_side(self):
        # Linux observed a one-frame overload here. Windows may finish without it.
        path=c.w.r.ct.ROOT/"experiments"/"so101_mug_contact_chronology"/"rollouts.json.gz"
        row, = (x for x in c.w.read(path) if x["split"]=="old" and
                x["seed"]==5610110 and x["item"]=="mug" and x["mode"]=="floor46")
        self.assertEqual(c.category(row),"airborne_unilateral")
        self.assertTrue(any(x["end"]=="damage" and x["right_censored"] and not x["confirmed"] for x in row["streaks"]))
        self.assertTrue(row["overload"]["contacts"])


if __name__=="__main__":
    unittest.main()
