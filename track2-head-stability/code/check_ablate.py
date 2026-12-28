"""Correctness checks for ablate.py: python check_ablate.py {gpt2|pythia-160m}

The reference side is the ordinary Hugging Face forward pass with its own small hook, not ablate.py's.

Logic is checked in float64, tolerance 1e-8 on logits and scores. In float32, Pythia-160M amplifies rounding: the
unmodified model already moves by up to 0.01 logits when only the batch size changes, so a float32 comparison cannot
tell a small bug from rounding. In float64 rounding is about 1e-10 at worst, and any real bug still shows.

Float32, which the study uses, is then compared with float64. Limits: the no-op must match the full model to 1e-5 of
the largest logit; the median error of ablate.py must be at most 3 times that of the plain Hugging Face pass, and at
most 1% of the median |score|. The largest errors are printed, without a limit.
"""
import copy
import sys
import time

import torch
from tokenizers import Tokenizer

import ablate

TOL = 1e-8
MIN_CHANGE = 0.1  # logits; replacing every head must do at least this much
SENTENCES = ["The weather was cold, so we stayed inside and read a long book by the fire.",
             "A small boat crossed the lake while two birds circled slowly above the trees."]
REFERENCE_HEADS = [(layer, head) for layer in (0, 1, 5, 6, 10, 11) for head in (2, 9)]  # early, middle, late
JOINT_HEADS = [(2, 1), (5, 5), (5, 8), (9, 6), (10, 7)]

failures = []


def report(label, value, limit, above=False):
    ok = value > limit if above else value <= limit
    print(f"{'PASS' if ok else 'FAIL'}  {label}: {value:.3g} ({'must exceed' if above else 'limit'} {limit:.3g})", flush=True)
    if not ok:
        failures.append(label)


def max_diff(a, b):
    return (a.double() - b.double()).abs().max().item()


@torch.inference_mode()
def full_pass(lm, tokens, donor=None, heads=()):
    """Last-position logits from the ordinary forward pass, and the input to each output projection.

    If heads are given, their 64 columns are overwritten from `donor`, the projection inputs of another pass.
    """
    inputs = []

    def make_hook(layer):
        def hook(_module, args):
            x = args[0].clone()
            for patched_layer, head in heads:
                if patched_layer == layer:
                    x[..., head * 64:(head + 1) * 64] = donor[layer][..., head * 64:(head + 1) * 64]
            inputs.append(x)
            return (x,)
        return hook

    handles = [p.register_forward_pre_hook(make_hook(layer)) for layer, p in enumerate(lm.projections)]
    logits = lm.hf(tokens).logits[:, -1]
    for handle in handles:
        handle.remove()
    return logits, inputs


@torch.inference_mode()
def attention_sum_error(lm, tokens, z):
    """Largest gap between the attention layer's output and the sum of per-head parts plus bias, relative."""
    worst = 0.0
    for layer, block in enumerate(lm.blocks):
        seen = []
        attention = block.attn if lm.is_gpt2 else block.attention
        handle = attention.register_forward_hook(lambda m, args, out: seen.append(out[0]))
        lm.hf(tokens)
        handle.remove()
        proj = lm.projections[layer]
        weight = proj.weight if lm.is_gpt2 else proj.weight.T  # Conv1D stores (in, out), Linear stores (out, in)
        parts = sum(z[layer][:, :, h] @ weight[h * 64:(h + 1) * 64] for h in range(lm.n_heads))
        worst = max(worst, max_diff(parts + proj.bias, seen[0]) / seen[0].abs().max().item())
    return worst


def reference_scores(lm, tokens, donor_tokens, io, s, head_sets):
    """Drop in logit difference per prompt and head set, one ordinary full pass each."""
    rows = torch.arange(len(tokens))
    clean, _ = full_pass(lm, tokens)
    _, donor = full_pass(lm, donor_tokens)
    drops = []
    for heads in head_sets:
        patched, _ = full_pass(lm, tokens, donor, heads)
        drops.append((clean[rows, io] - clean[rows, s]) - (patched[rows, io] - patched[rows, s]))
    return torch.stack(drops, dim=1)


def check_batch(lm32, lm64, label, tokens, donor, io, s):
    print(f"-- {label}: {tokens.shape[0]} prompts x {tokens.shape[1]} tokens")
    every_head = [(layer, head) for layer in range(lm64.n_layers) for head in range(lm64.n_heads)]
    singles = [[lh] for lh in REFERENCE_HEADS]
    columns = [layer * lm64.n_heads + head for layer, head in REFERENCE_HEADS]

    full, _ = full_pass(lm64, tokens)
    clean = lm64.run_clean(tokens)
    report("1 no-op, all 144 heads, logits vs full model, float64",
           max_diff(lm64.run_patched(tokens, clean.z, every_head), full), TOL)
    full32, _ = full_pass(lm32, tokens)
    report("1 the same in float32",
           max_diff(lm32.run_patched(tokens, lm32.run_clean(tokens).z, every_head), full32),
           1e-5 * full32.abs().max().item())

    report("2 per-head parts sum to attention output, relative, float64",
           attention_sum_error(lm64, tokens, clean.z), 1e-12)

    scores = lm64.head_scores(tokens, donor, io, s)
    ref = reference_scores(lm64, tokens, donor, io, s, singles + [JOINT_HEADS])
    report("3 head_scores vs full passes, 12 heads in layers 0 1 5 6 10 11", max_diff(scores[:, columns], ref[:, :-1]), TOL)

    knock = torch.stack([lm64.knockout(tokens, donor, heads, io, s) for heads in singles], dim=1)
    report("4 knockout of one head vs head_scores, same 12 heads", max_diff(knock, scores[:, columns]), TOL)
    report("4 head_scores, uneven batches (2 prompts x 5 heads) vs default",
           max_diff(lm64.head_scores(tokens, donor, io, s, prompts_per_batch=2, heads_per_batch=5), scores), TOL)
    joint = lm64.knockout(tokens, donor, JOINT_HEADS, io, s)
    report("4 knockout of 5 heads vs one full pass", max_diff(joint, ref[:, -1]), TOL)
    cached = lm64.knockout(tokens, lm64.run_clean(donor).z, JOINT_HEADS, io, s, prompts_per_batch=2, clean=clean)
    report("4 knockout of 5 heads, supplied caches and batch size 2 vs default", max_diff(cached, joint), TOL)

    mean = lm64.mean_z(donor, batch=2)
    _, inputs = full_pass(lm64, donor)
    mean_inputs = [x.mean(0, keepdim=True).expand_as(x) for x in inputs]
    logits, _ = full_pass(lm64, tokens, mean_inputs, JOINT_HEADS)
    rows = torch.arange(len(tokens))
    expected = (full[rows, io] - full[rows, s]) - (logits[rows, io] - logits[rows, s])
    report("4 mean ablation of 5 heads vs one full pass", max_diff(lm64.knockout(tokens, mean, JOINT_HEADS, io, s), expected), TOL)

    changed = (lm64.run_patched(tokens, donor, every_head) - full).abs().amax(1).min().item()
    report("5 all heads replaced by donor, smallest change over prompts", changed, MIN_CHANGE, above=True)

    scores32 = lm32.head_scores(tokens, donor, io, s)
    error = (scores32.double() - scores).abs()
    plain = (reference_scores(lm32, tokens, donor, io, s, singles).double() - ref[:, :-1]).abs()
    size = scores.abs().median().item()
    report("6 float32 head_scores, median error vs plain float32 pass (x3)",
           error[:, columns].median().item(), 3 * plain.median().item())
    report("6 float32 head_scores, median error vs 1% of median |score|", error.median().item(), 0.01 * size)
    other = lm32.head_scores(tokens, donor, io, s, prompts_per_batch=2, heads_per_batch=5)
    print(f"      float32 error over 144 heads: median {error.median():.1e}, 99th percentile "
          f"{error.flatten().quantile(0.99):.1e}, max {error.max():.1e}; plain pass, 12 heads: max {plain.max():.1e}")
    print(f"      float32 change with batch size: max {max_diff(other, scores32):.1e}. "
          f"|score|: median {size:.3g}, max {scores.abs().max():.3g}")


def main():
    name = sys.argv[1]
    torch.set_num_threads(4)
    start = time.perf_counter()
    lm32 = ablate.load(name)
    assert all(p.dtype == torch.float32 for p in lm32.hf.parameters())
    lm64 = ablate.HeadModel(copy.deepcopy(lm32.hf).double())

    gen = torch.Generator().manual_seed(0)
    vocab = 50000  # below both vocabulary sizes
    n = 3
    tokens, donor = torch.randint(vocab, (2, n, 18), generator=gen)
    io, s = torch.randint(vocab, (2, n), generator=gen)
    check_batch(lm32, lm64, "random token ids", tokens, donor, io, s)

    tokenizer = Tokenizer.from_file(str(ablate.MODELS_DIR / name / "tokenizer.json"))
    encoded = [tokenizer.encode(text).ids for text in SENTENCES]
    length = min(map(len, encoded))
    tokens = torch.tensor([ids[:length] for ids in encoded])
    ids = [[tokenizer.encode(w).ids[0] for w in pair] for pair in ((" house", " river"), (" water", " sky"))]
    check_batch(lm32, lm64, "plain sentences, each the donor for the other", tokens, tokens.flip(0), *torch.tensor(ids))

    print(f"{name}: {'FAILED ' + str(failures) if failures else 'all checks passed'}, "
          f"{time.perf_counter() - start:.1f} s")
    sys.exit(bool(failures))


if __name__ == "__main__":
    main()
