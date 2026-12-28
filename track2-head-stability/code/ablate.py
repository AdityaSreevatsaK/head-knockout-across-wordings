"""Replace attention-head outputs in GPT-2 small and Pythia-160M, using plain PyTorch hooks.

A head's output z is its 64-wide slice of the input to the attention output projection. Shapes used throughout:
  tokens  (n_prompts, pos)                       equal lengths, no padding
  z       (n_layers, n_prompts, pos, n_heads, d_head)
  donor   either donor tokens, shape (n_prompts, pos), or z values to insert. z may have n_prompts = 1, which is then
          used for every prompt; that is how mean ablation works (see mean_z).
"""
import os
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

import torch

# transformers 4.56.2 refuses to import only because its version check rejects the installed huggingface-hub 1.33.0.
# The parts used here work with that version, so the check is replaced by a stub. Local files only, never the network.
os.environ["HF_HUB_OFFLINE"] = "1"
_stub = types.ModuleType("transformers.dependency_versions_check")
_stub.dep_version_check = lambda *args, **kwargs: None
sys.modules.setdefault("transformers.dependency_versions_check", _stub)
from transformers.models.gpt2.modeling_gpt2 import GPT2LMHeadModel  # noqa: E402
from transformers.models.gpt_neox.modeling_gpt_neox import GPTNeoXForCausalLM  # noqa: E402

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


class Clean(NamedTuple):
    logits: torch.Tensor  # (n_prompts, vocab), last position only
    resid: torch.Tensor  # (n_layers, n_prompts, pos, d_model), the residual entering each block
    z: torch.Tensor


class HeadModel:
    def __init__(self, hf):
        self.hf = hf
        if isinstance(hf, GPT2LMHeadModel):
            body = hf.transformer
            self.blocks, self.norm, self.unembed = body.h, body.ln_f, hf.lm_head
            self.projections = [b.attn.c_proj for b in self.blocks]
        else:
            body = hf.gpt_neox
            self.blocks, self.norm, self.unembed = body.layers, body.final_layer_norm, hf.embed_out
            self.projections = [b.attention.dense for b in self.blocks]
        self.body = body
        self.is_gpt2 = isinstance(hf, GPT2LMHeadModel)
        self.n_layers = hf.config.num_hidden_layers
        self.n_heads = hf.config.num_attention_heads
        self.d_head = hf.config.hidden_size // self.n_heads

    # --- forward pieces ---

    def _embed(self, tokens):
        if self.is_gpt2:
            return self.body.wte(tokens) + self.body.wpe(torch.arange(tokens.shape[1]))
        return self.body.embed_in(tokens)

    def _run_blocks(self, h, start=0, entering=None):
        """Run blocks from `start` on. If `entering` is a list, the residual entering each block is appended to it."""
        extra = {}
        if not self.is_gpt2:
            extra["position_embeddings"] = self.body.rotary_emb(h, torch.arange(h.shape[1])[None])
        for block in self.blocks[start:]:
            if entering is not None:
                entering.append(h)
            out = block(h, **extra)
            h = out[0] if isinstance(out, tuple) else out
        return h

    def _logit_diff(self, h, io_ids, s_ids):
        """IO minus S logit at the last position. Neither model has an unembedding bias."""
        w = self.unembed.weight
        return (self.norm(h[:, -1]) * (w[io_ids] - w[s_ids])).sum(-1)

    @contextmanager
    def _edit_z(self, edits):
        """While active, edits[layer](z) changes that layer's z, shape (batch, pos, n_heads, d_head), in place."""

        def make_hook(edit):
            def hook(_module, args):
                z = args[0].unflatten(-1, (self.n_heads, self.d_head)).clone()
                edit(z)
                return (z.flatten(-2),)
            return hook

        handles = [self.projections[layer].register_forward_pre_hook(make_hook(e)) for layer, e in edits.items()]
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()

    # --- public API ---

    @torch.inference_mode()
    def run_clean(self, tokens):
        entering, zs = [], []
        with self._edit_z({layer: lambda z: zs.append(z) for layer in range(self.n_layers)}):
            h = self._run_blocks(self._embed(tokens), entering=entering)
        return Clean(self.unembed(self.norm(h[:, -1])), torch.stack(entering), torch.stack(zs))

    @torch.inference_mode()
    def mean_z(self, tokens, batch=64):
        """Mean head outputs over prompts, per layer, position and head. Pass the result as `donor`."""
        total = sum(self.run_clean(t).z.sum(1, keepdim=True) for t in tokens.split(batch))
        return total / len(tokens)

    @torch.inference_mode()
    def head_scores(self, tokens, donor, io_ids, s_ids, prompts_per_batch=8, heads_per_batch=4):
        """Drop in logit difference when each head alone is replaced, shape (n_prompts, n_layers * n_heads).

        Column layer * n_heads + head. Each forward pass holds prompts_per_batch * heads_per_batch rows.
        """
        self._validate(tokens, donor, io_ids, s_ids)
        scores = torch.empty(len(tokens), self.n_layers, self.n_heads, dtype=self.unembed.weight.dtype)
        for rows in _slices(len(tokens), prompts_per_batch):
            clean, donor_z = self.run_clean(tokens[rows]), self._donor_z(donor, rows)
            io, s = io_ids[rows], s_ids[rows]
            clean_ld = self._logit_diff_from_logits(clean.logits, io, s)
            n = len(io)
            for layer in range(self.n_layers):
                for heads in _slices(self.n_heads, heads_per_batch):
                    k = heads.stop - heads.start

                    def edit(z):
                        z = z.unflatten(0, (k, n))
                        for i in range(k):
                            z[i, :, :, heads.start + i] = donor_z[layer, :, :, heads.start + i]

                    with self._edit_z({layer: edit}):
                        h = self._run_blocks(clean.resid[layer].repeat(k, 1, 1), start=layer)
                    patched_ld = self._logit_diff(h, io.repeat(k), s.repeat(k)).view(k, n)
                    scores[rows, layer, heads] = (clean_ld - patched_ld).T
        return scores.flatten(1)

    @torch.inference_mode()
    def run_patched(self, tokens, donor, heads):
        """Last-position logits with all of `heads`, a list of (layer, head), replaced at once. One batch."""
        self._validate(tokens, donor)
        h = self._run_joint(self._embed(tokens), self._donor_z(donor, slice(0, len(tokens))), heads, start=0)
        return self.unembed(self.norm(h[:, -1]))

    @torch.inference_mode()
    def knockout(self, tokens, donor, heads, io_ids, s_ids, prompts_per_batch=32, clean=None):
        """Drop in logit difference when all of `heads`, a list of (layer, head), are replaced at once.

        Donor values come from the unpatched donor run. When testing many head sets on the same prompts, pass
        clean=run_clean(tokens) and donor=run_clean(donor_tokens).z, so that only the patched run is repeated.
        """
        self._validate(tokens, donor, io_ids, s_ids)
        first = min((layer for layer, _ in heads), default=0)
        drops = []
        for rows in _slices(len(tokens), prompts_per_batch):
            if clean is None:
                c = self.run_clean(tokens[rows])
                logits, resid = c.logits, c.resid[first]
            else:
                logits, resid = clean.logits[rows], clean.resid[first, rows]
            h = self._run_joint(resid, self._donor_z(donor, rows), heads, start=first)
            io, s = io_ids[rows], s_ids[rows]
            drops.append(self._logit_diff_from_logits(logits, io, s) - self._logit_diff(h, io, s))
        return torch.cat(drops)

    # --- helpers ---

    def _run_joint(self, h, donor_z, heads, start):
        by_layer = {}
        for layer, head in heads:
            if not (0 <= layer < self.n_layers and 0 <= head < self.n_heads):
                raise ValueError(f"no such head: {(layer, head)}")
            by_layer.setdefault(layer, []).append(head)

        def make_edit(layer, layer_heads):
            def edit(z):
                z[:, :, layer_heads] = donor_z[layer][:, :, layer_heads]
            return edit

        with self._edit_z({layer: make_edit(layer, hs) for layer, hs in by_layer.items()}):
            return self._run_blocks(h, start=start)

    def _donor_z(self, donor, rows):
        if donor.dim() == 2:
            return self.run_clean(donor[rows]).z
        return donor if donor.shape[1] == 1 else donor[:, rows]

    @staticmethod
    def _logit_diff_from_logits(logits, io_ids, s_ids):
        i = torch.arange(len(logits))
        return logits[i, io_ids] - logits[i, s_ids]

    def _validate(self, tokens, donor, *id_lists):
        n, pos = tokens.shape
        if donor.dim() == 2:
            ok = donor.shape == tokens.shape
        else:
            ok = donor.shape[1] in (1, n) and donor.shape == (self.n_layers, donor.shape[1], pos, self.n_heads,
                                                              self.d_head)
        if not ok:
            raise ValueError(f"donor shape {tuple(donor.shape)} does not fit tokens {(n, pos)}")
        if any(ids.shape != (n,) for ids in id_lists):
            raise ValueError("io_ids and s_ids need one token id per prompt")


def _slices(total, size):
    return [slice(i, min(i + size, total)) for i in range(0, total, size)]


def load(name):
    """name is a folder in ai-studies/models: 'gpt2' or 'pythia-160m'. Float32, CPU, eval mode."""
    cls = {"gpt2": GPT2LMHeadModel, "pythia-160m": GPTNeoXForCausalLM}[name]
    hf, info = cls.from_pretrained(MODELS_DIR / name, dtype=torch.float32, local_files_only=True,
                                   use_safetensors=True, output_loading_info=True)
    # Weights absent from the file would be randomly initialised with only a warning.
    if info["missing_keys"] or info["mismatched_keys"]:
        raise RuntimeError(f"incomplete weights for {name}: {info}")
    return HeadModel(hf.eval())
