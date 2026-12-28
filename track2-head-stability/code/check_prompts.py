"""Quick checks of prompts.py. Run: python check_prompts.py"""
import subprocess
import sys
from itertools import combinations
from pathlib import Path

import torch

import prompts as P

N, SEED = 100, 0
CELLS = [("discovery", "d1"), ("discovery", "d2"), ("heldout", "h1"), ("pilot", "p1")]
LEXICAL_SHAPE = {"ABBA": (15, 6), "BABA": (15, 8)}  # plan.md: token length and S-to-S distance of every lexical wording


def check_lists():
    words = P.PLACES + P.OBJECTS + [n for pool in P.NAMES.values() for n in pool]
    assert len(words) == len(set(words)), "repeated word in or across lists"  # so pools are disjoint
    bad = [w for w in words if not P.is_single_token(w)]
    assert not bad, f"not one token: {bad}"
    assert not [o for o in P.OBJECTS if o[0] in "aeiou"], "object needs 'an'"


def check_tuples():
    draws = {c: P.sample_tuples(*c, N, SEED) for c in CELLS}
    for (pool, draw), ts in draws.items():
        assert len({t[:4] for t in ts}) == N, "duplicate tuple"
        assert ts == P.sample_tuples(pool, draw, N, SEED), "not repeatable"
        assert ts != P.sample_tuples(pool, draw, N, SEED + 1), "seed ignored"
        for t in ts:
            used = {t.io, t.s, *t.donor}
            assert len(used) == 5 and used <= set(P.NAMES[pool]), t
    for a, b in combinations(CELLS, 2):
        shared = len({t[:4] for t in draws[a]} & {t[:4] for t in draws[b]})
        print(f"tuples shared by {'/'.join(a)} and {'/'.join(b)}: {shared} of {N}")
        assert draws[a] != draws[b] and shared < N / 10, "draws are not independent"
    # A fresh interpreter has a different string-hash seed.
    code = f"import prompts as P; print(P.sample_tuples('discovery', 'd1', {N}, {SEED}))"
    fresh = subprocess.run(
        [sys.executable, "-c", code], cwd=Path(__file__).parent,
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    assert fresh == str(draws["discovery", "d1"]), "differs between processes"


def check_cell(model, wording, order, pool, draw):
    c = P.build(model, wording, order, pool, draw, N, SEED)
    clean, donor, io, s = c["clean"], c["donor"], c["io_ids"], c["s_ids"]
    assert c["tuples"] == P.sample_tuples(pool, draw, N, SEED), "tuples depend on wording"
    assert clean.shape == donor.shape and clean.dtype == donor.dtype == torch.long
    assert io.shape == s.shape == (N,)
    tok = P.tokenizer(model)
    bos = tok.token_to_id(P.BOS)
    assert (clean[:, 0] == bos).all() and (donor[:, 0] == bos).all()
    assert ((clean == bos).sum(1) == 1).all()
    assert ((clean == io[:, None]).sum(1) == 1).all(), "IO must appear once"
    assert ((clean == s[:, None]).sum(1) == 2).all(), "S must appear twice"
    io_at = (clean == io[:, None]).int().argmax(1)
    s_at = (clean == s[:, None]).int().argmax(1)
    assert ((io_at < s_at) == (order == "ABBA")).all(), "wrong name order"
    # Clean and donor may differ only at the three name slots, which hold the donor names.
    differ = clean != donor
    is_name = (clean == io[:, None]) | (clean == s[:, None])
    assert (differ == is_name).all(), "donor differs outside the name slots"
    for i, t in enumerate(c["tuples"]):
        want = [tok.token_to_id("Ġ" + d) for d in t.donor]
        assert donor[i][is_name[i]].tolist() == want, "wrong donor names"
    assert all(x == x.rstrip() for x in c["texts"] + c["donor_texts"]), "trailing space"
    assert (clean[:, -1] == tok.token_to_id("Ġto")).all()
    return c


def shape(cell):
    """(token length with the start token, tokens from the first to the second S). Both are the same for all prompts."""
    is_s = cell["clean"] == cell["s_ids"][:, None]
    first = is_s.int().argmax(1)
    second = is_s.shape[1] - 1 - is_s.flip(1).int().argmax(1)
    distances = set((second - first).tolist())
    assert len(distances) == 1, f"S-to-S distance differs between prompts: {distances}"
    return is_s.shape[1], distances.pop()


def main():
    check_lists()
    print("names:", {k: len(v) for k, v in P.NAMES.items()},
          "places:", len(P.PLACES), "objects:", len(P.OBJECTS))
    check_tuples()

    shapes, examples = {}, []
    for model in P.MODELS:
        for wording in P.WORDINGS:
            for order in P.ORDERS:
                cells = [check_cell(model, wording, order, *c) for c in CELLS]
                shapes.setdefault((wording, order), set()).update(map(shape, cells))
                if model == P.MODELS[0]:
                    pilot = cells[-1]
                    examples.append((wording, order, pilot["texts"][0], pilot["donor_texts"][0]))

    print("\nsame in both tokenizers: token length including <|endoftext|>, and tokens from the first to the second S")
    print("wording", "length", *(f"S-to-S {order}" for order in P.ORDERS), sep="\t")
    for wording in P.WORDINGS:
        found = [shapes[wording, order] for order in P.ORDERS]
        assert all(len(x) == 1 for x in found), f"{wording}: shape differs between draws or tokenizers: {found}"
        (length, abba), (other_length, baba) = (next(iter(x)) for x in found)
        assert length == other_length, f"{wording}: length differs between name orders"
        if wording.startswith("lex"):
            assert found == [{LEXICAL_SHAPE[order]} for order in P.ORDERS], f"{wording}: not the lexical shape: {found}"
        print(wording, length, abba, baba, sep="\t")
    print("\nexamples (pilot pool)")
    for wording, order, clean, donor in examples:
        print(f"{wording} {order}\n  clean: {clean}\n  donor: {donor}")
    print("\nall checks passed")


if __name__ == "__main__":
    main()
