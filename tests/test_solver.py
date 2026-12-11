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
        # with no catalog the element size cannot be settled: the field is ambiguous and lists both readings
        self.assertEqual(r["fields"]["hidden"]["status"], "ambiguous")
        self.assertEqual({v["hidden"] for v in r["fields"]["hidden"]["values"]}, {1024, 512})
        # a catalog model that matches only the bf16 reading settles it
        m = [{"name": "m", "kind": "dense", "layers": L, "hidden": h, "ffn": 4096, "heads": 8, "kv_heads": 8, "vocab": 1000}]
        r = solver.solve(tpsp(L, tok * h * 2, tok, g, 6), models=m)
        self.assertEqual(r["fields"]["hidden"]["value"], h)
        self.assertEqual(r["fields"]["dtype_bytes"]["value"], 2)
        # fp32 activations: the same bytes with a catalog model at hidden 512 settle it the other way
        m2 = [dict(m[0], hidden=512)]
        r = solver.solve(tpsp(L, tok * h * 2, tok, g, 6), models=m2)
        self.assertEqual(r["fields"]["hidden"]["value"], 512)
        self.assertEqual(r["fields"]["dtype_bytes"]["value"], 4)
        self.assertEqual(r["layout"]["microbatches"]["value"], 6)

    def test_unrecognised(self):
        r = solver.solve(Trace([("ALLREDUCE", 1 << 20, 8)] * 10, source="x"), models=[])
        self.assertTrue(r["unsupported"])


def pipeline_stage(n, F, tokens, g, M, role, pp, r=0):
    """One stage of a 1F1B pipeline: the stage's own collectives plus send/receive."""
    first, last = role == "first", role == "last"
    fwd = ([("REDUCESCATTER", F, g)] if first else []) + [("ALLGATHER", F // g, g), ("REDUCESCATTER", F, g)] * (2 * n) + ([("ALLGATHER", F // g, g), ("ALLREDUCE", tokens * 4, g), ("ALLREDUCE", tokens * 8, g)] if last else [])
    bwd = ([("ALLGATHER", F // g, g), ("REDUCESCATTER", F, g)] if last else []) + [("ALLGATHER", F // g, g), ("ALLGATHER", F // g, g), ("REDUCESCATTER", F, g)] * (2 * n) + ([("ALLGATHER", F // g, g)] if first else [])
    extra = [("ALLGATHER", F // g, g), ("REDUCESCATTER", F, g)] * (2 * r)
    ev = []
    for _ in range(M):
        if not first: ev.append(("RECV", F // g, 0))
        ev += fwd
        if not last: ev.append(("SEND", F // g, 0))
        if not last: ev.append(("RECV", F // g, 0))
        ev += extra + bwd
        if not first: ev.append(("SEND", F // g, 0))
    return Trace(ev, source="synthetic", pp=pp)


class Pipeline(unittest.TestCase):
    def test_roles_and_layers(self):
        F, tok, g = 4096 * 1024 * 2, 4096, 4
        for role in ("first", "middle", "last"):
            for r in (0, 3):
                r_ = solver.solve(pipeline_stage(10, F, tok, g, 6, role, 4, r), models=[])
                self.assertEqual(r_["layout"]["stage_role"]["value"], role)
                self.assertEqual(r_["fields"]["layers_per_stage"]["value"], 10, (role, r))
                self.assertEqual(r_["layout"]["microbatches"]["value"], 6)
                self.assertEqual(r_["layout"]["recompute_layers"]["value"], r)
                self.assertEqual(r_["fields"]["layers"]["value"], 40)

    def test_without_pp_layers_are_ambiguous(self):
        r_ = solver.solve(pipeline_stage(10, 4096 * 1024 * 2, 4096, 4, 6, "middle", None), models=[])
        self.assertEqual(r_["fields"]["layers"]["status"], "ambiguous")
        self.assertEqual(r_["fields"]["layers_per_stage"]["value"], 10)


if __name__ == "__main__":
    unittest.main()


def test_exposure_ledger_lists_not_exposed_and_tiers():
    from archaudit import exposure
    res = {"fields": {"hidden": {"value": 8192, "status": "exact"}, "layers": {"value": 80}, "tokens_per_microbatch": {"value": 8192}},
           "layout": {"tp": {"value": 8}, "microbatches": {"value": 4}, "recompute_layers": {"value": 0}}, "candidates": [], "family": ["dense"]}
    rows = exposure.build(res)
    by = {r["item"]: r for r in rows}
    assert by["layers"]["value"] == 80 and by["layers"]["tier"] == "read"
    assert by["retraining cadence"]["tier"] == "not exposed"
    assert by["number of training steps / total run length"]["exposed"] == "no"
    assert any("billion" in str(r["value"]) for r in rows)   # parameter range from hidden and layers


def test_shapes_derive_reads_architecture_from_operator_shapes():
    from archaudit import shapes
    # a Mixtral-8x22B-like rank at tp=4, as the operators record it
    sc = {"shapes": {
        "_LayerNormLinear": {"[[1024, 1, 6144], [6144], [], [2048, 6144], [], [0]]": 1},
        "FusedRoPEFunc": {"[[4096, 1, 12, 128], [4096, 1, 1, 128], []]": 1, "[[4096, 1, 2, 128], [4096, 1, 1, 128], []]": 1},
        "SwiGLUFunction": {"[[8192, 8192], []]": 1},
        "aten::topk": {"[[1024, 8], [], [], [], []]": 1},
        "aten::softmax": {"[[1024, 2], [], []]": 1, "[[1024, 8], [], []]": 1},
        "aten::embedding": {"[[8064, 6144], [1, 4096], [], [], []]": 1}},
        "kinds": {}, "sm": {"90": 5}}
    d = shapes.derive(sc, 4, 4096, 0, 56, 4)
    v = {k: x["value"] for k, x in d.items()}
    assert (v["attention_heads"], v["kv_heads"], v["head_dim"], v["ffn_width"]) == (48, 8, 128, 16384)
    assert (v["experts"], v["experts_per_token"], v["sequence_length"], v["vocab_padded"]) == (8, 2, 4096, 32256)
    assert v["attention_kind"] == "grouped-query" and v["norm"] == "RMSNorm" and v["gpu_architecture"].startswith("Hopper")
    assert 140e9 < v["parameters_blocks"] + v["parameters_embedding"] < 141e9      # the published Mixtral-8x22B size


def test_hyperparams_from_recorded_scalars():
    from archaudit import hyperparams as H
    rec = {"aten::dropout": ["[[1, 2, 0, 8, 4, 'cpu'], 0.1, True]"],
           "aten::cross_entropy_loss": ["[[1, 2, 0, 8, 4, 'cpu'], [3, 4, 0, 8, 8, 'cpu'], '<None>', 1, -100, 0.1]"],
           "aten::_fused_adamw_": ["[[[1]], [], [[2]], 7.5e-05, 0.9, 0.95, 0.1, 0.0, False, False, '<None>', '<None>']",
                                   "[[[1]], [], [[2]], 0.00015, 0.9, 0.95, 0.1, 0.0, False, False, '<None>', '<None>']"]}
    r = H.derive(rec)
    assert r["dropout_probability"]["value"] == [0.1] and r["label_smoothing"]["value"] == [0.1]
    assert r["optimizer_learning_rate_by_step"]["value"] == [7.5e-05, 0.00015] and r["optimizer_betas"]["value"] == [0.9, 0.95]
    # a foreach AdamW: the bias correction sqrt(1 - 0.95^t) gives the step index
    import math
    rec2 = {"aten::_foreach_div_": [f"[[[1]], [{round(math.sqrt(1 - 0.95 ** t), 6)}, {round(math.sqrt(1 - 0.95 ** t), 6)}]]" for t in (1, 2, 3)],
            "aten::_foreach_mul_": ["[[[1]], 0.95]"]}
    assert H.derive(rec2)["optimizer_step_index"]["value"] == [1, 2, 3]
    # an optimizer inside an extension records nothing
    assert not any(k.startswith("optimizer_") for k in H.derive({"aten::dropout": ["[[1], 0.0, True]"]}))
