# Draft notes (remove before anything is published)

Created 2026-12-11 as a local repo with no remote. Nothing here is published or pushed.

## Owner decisions (yours, not assumed)

1. Name of the repo. "What does a Chakra trace give away?" is a placeholder.
2. License for the repo and for any code in it.
3. Whether to publish at all, and when.
4. Whether to tell the MLCommons Chakra working group before release (a courtesy, not a requirement).
5. How much of weft to name in section 3, and whether the disclosure line is worded the way you want.
6. Whether the tool in section 1 ships in the first release or the repo starts as analysis plus the blind test.

## Things I would check before anyone relies on this text

- The Llama numbers in section 1 were derived by hand in earlier work in a separate repository (`scripts/chakra_graph.py`, `chakra_period.py`, `workload_gen.py`). They match the public Llama-3 70B configuration, but the trace file itself is not in this repo and its redistribution rights are unknown. Nothing here includes it.
- "Checked against the weft repo as of this draft": I looked at one local checkout, which may be stale. In it the licensed fabric simulator ran in the cloud. Notes from other sessions say that runtime moved between providers, so recheck before publishing.
- The statement that data-parallel contention factors were the same at 1, 4 and 16 GiB buffers is from `weft_capacity`'s fabric table notes in a separate repository (open-loop, one fabric family). Not rechecked for this draft.
- The commands in section 4 are examples, not tested here.

## Rules kept

- No tool or AI attribution anywhere in this repo.
- No real traces, no customer data, no secrets.
- Claims carry a status: `built`, `prototype` or `planned`.
