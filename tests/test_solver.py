import json, os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from archaudit import solver
from archaudit.events import Trace


def tpsp(L, F, tokens, g, mb, r=0):
    ev = []
    for _ in range(mb):
        ev += [("REDUCESCATTER", F, g)]
        for _ in range(2 * L):
            ev += [("ALLGATHER", F // g, g), ("REDUCESCATTER", F, g)]
        ev += [("ALLGATHER", F // g, g), ("ALLREDUCE", tokens * 4, g), ("ALLREDUCE", tokens * 8, g)]
        ev += [("ALLGATHER", F // g, g), ("REDUCESCATTER", F, g)]
        for _ in range(2 * L):
            ev += [("ALLGATHER", F // g, g), ("ALLGATHER", F // g, g), ("REDUCESCATTER", F, g)]
        ev += [("ALLGATHER", F // g, g)]
    return Trace(ev, source="synthetic")


class T(unittest.TestCase):
    def test_tpsp(self):
        L, h, tok, g = 12, 1024, 4096, 4
        r = solver.solve(tpsp(L, tok * h * 2, tok, g, 6), models=[])
        self.assertEqual(r["layout"]["tp"]["value"], g)
        self.assertEqual(r["fields"]["layers"]["value"], L)
        self.assertEqual(r["fields"]["hidden"]["value"], h)
        self.assertEqual(r["layout"]["microbatches"]["value"], 6)

    def test_unrecognised(self):
        r = solver.solve(Trace([("ALLREDUCE", 1 << 20, 8)] * 10, source="x"), models=[])
        self.assertTrue(r["unsupported"])


if __name__ == "__main__":
    unittest.main()
