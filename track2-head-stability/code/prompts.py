"""Deterministic indirect-object (IOI) prompts: 16 wordings x 2 name orders.

Held-out tuples are the same in every cell (wording x name order), so evaluation
cells differ only in wording and name order. Discovery tuples are sampled
separately for every cell and draw: run_study.py gives each its own draw label.
The word lists below are frozen: editing them changes every prompt in the study.
"""
import random
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import torch
from tokenizers import Tokenizer

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
MODELS = ("gpt2", "pythia-160m")
BOS = "<|endoftext|>"

# {A}, {B}: the two names in the order set by the name order. {S}: the repeated giver.
WORDINGS = {
    "lex1": "When {A} and {B} went to the {place}, {S} gave a {object} to",
    "lex2": "After {A} and {B} came to the {place}, {S} handed a {object} to",
    "lex3": "Once {A} and {B} got to the {place}, {S} passed a {object} to",
    "lex4": "While {A} and {B} were at the {place}, {S} gave a {object} to",
    "lex5": "As {A} and {B} walked to the {place}, {S} offered a {object} to",
    "lex6": "Before {A} and {B} drove to the {place}, {S} gave a {object} to",
    "lex7": "When {A} and {B} arrived at the {place}, {S} presented a {object} to",
    "lex8": "After {A} and {B} returned to the {place}, {S} brought a {object} to",
    "cl1": "Then {A} and {B} went to the {place}, and {S} gave a {object} to",
    "cl2": "Then {A} and {B} went to the {place}. There, {S} gave a {object} to",
    "cl3": "The {place} was where {A} and {B} went, and {S} gave a {object} to",
    "cl4": "There was a {object} at the {place} where {A} and {B} went, and {S} gave it to",
    "cl5": "At the {place}, {A} and {B} sat down, and {S} gave a {object} to",
    "cl6": "The friends {A} and {B} met at the {place}, where {S} gave a {object} to",
    "cl7": "When {A} and {B} went to the {place}, a {object} was given by {S} to",
    "cl8": "It was at the {place} that {A} met {B}, and {S} gave a {object} to",
}
ORDERS = ("ABBA", "BABA")  # ABBA: IO named first. BABA: S named first.

# Each word is one token with a leading space in both tokenizers (see is_single_token).
# Names that are also common words, places, brands or mainly surnames were left out,
# as were close variants (Sara/Sarah, Steven/Stephen). Each pool is half female, half male.
NAMES = {
    "discovery": (
        "Alice Andrea Barbara Catherine Deborah Dorothy Emily Frances Jane Julia Laura Lisa "
        "Margaret Mary Michelle Nicole Patricia Ruth Sharon Susan Amanda Christine Ellen Karen "
        "Aaron Anthony Brandon Christopher David Douglas Eric George Jacob Jeremy Joshua Kenneth "
        "Matthew Nicholas Paul Richard Ryan Stephen Victor William Adam Daniel Henry Kevin"
    ).split(),
    "heldout": (
        "Amy Angela Betty Claire Diane Elizabeth Emma Hannah Jennifer Kathleen Lauren Louise "
        "Maria Megan Molly Nina Rachel Sandra Sophie Teresa Anna Donna Helen Linda "
        "Albert Arthur Brian Charles Dennis Dylan Ethan Gregory James Jonathan Justin Kyle "
        "Michael Oliver Peter Robert Samuel Thomas Vincent Andrew Connor Edward Jason Patrick"
    ).split(),
    "pilot": (
        "Caroline Eva Jessica Lucy Martha Melissa Nancy Olivia Rebecca Sarah Stephanie Wendy "
        "Alexander Benjamin Derek Gary Joseph Keith Nathan Philip Roger Simon Timothy Walter"
    ).split(),
}
PLACES = (
    "store park school hospital office beach restaurant station "
    "library museum garden church market hotel farm theater"
).split()
OBJECTS = (
    "ball book drink key letter gift ring pen card bottle map snack hat ticket cup camera"
).split()


class Tuple(NamedTuple):
    io: str
    s: str
    place: str
    object: str
    donor: tuple[str, str, str]  # names for the {A}, {B} and {S} slots of the donor prompt


@lru_cache
def tokenizer(model_name: str) -> Tokenizer:
    if model_name not in MODELS:
        raise ValueError(f"unknown model {model_name!r}; expected one of {MODELS}")
    return Tokenizer.from_file(str(MODELS_DIR / model_name / "tokenizer.json"))


def is_single_token(word: str) -> bool:
    """True if ' word' is one token in every study tokenizer. Used to filter the lists."""
    return all(
        len(tokenizer(m).encode(" " + word, add_special_tokens=False).ids) == 1 for m in MODELS
    )


def sample_tuples(pool: str, draw: str, n: int, seed: int) -> list[Tuple]:
    """n tuples with no repeated (io, s, place, object).

    Each (pool, draw, seed) has its own random stream. A smaller n gives a prefix of a larger n.
    """
    names = NAMES[pool]
    limit = len(names) * (len(names) - 1) * len(PLACES) * len(OBJECTS)
    if not 0 < n <= limit // 2:  # half: keeps rejection sampling fast
        raise ValueError(f"n must be between 1 and {limit // 2}, got {n}")
    # A string seed is hashed with SHA-512, so it does not depend on PYTHONHASHSEED.
    rng = random.Random(f"{pool}|{draw}|{seed}")
    seen, out = set(), []
    while len(out) < n:
        io, s, *donor = rng.sample(names, 5)
        key = (io, s, rng.choice(PLACES), rng.choice(OBJECTS))
        if key not in seen:
            seen.add(key)
            out.append(Tuple(*key, tuple(donor)))
    return out


def render(t: Tuple, wording: str, order: str) -> tuple[str, str]:
    """(clean, donor) texts for one tuple."""
    if order not in ORDERS:
        raise ValueError(f"unknown order {order!r}; expected one of {ORDERS}")
    a, b = (t.io, t.s) if order == "ABBA" else (t.s, t.io)
    template = WORDINGS[wording]
    clean = template.format(A=a, B=b, S=t.s, place=t.place, object=t.object)
    d1, d2, d3 = t.donor
    donor = template.format(A=d1, B=d2, S=d3, place=t.place, object=t.object)
    return clean, donor


def build(
    model_name: str, wording: str, order: str, pool: str, draw: str, n: int, seed: int
) -> dict:
    """One cell of prompts.

    clean, donor: LongTensor [n, length], starting with <|endoftext|>.
    io_ids, s_ids: LongTensor [n], ids of ' IO' and ' S'.
    texts, donor_texts: lists of str, without <|endoftext|>.
    tuples: the sampled Tuples. They depend only on pool, draw, n and seed, so cells
        share tuples only if they are given the same draw label.
    """
    tok = tokenizer(model_name)
    tuples = sample_tuples(pool, draw, n, seed)
    texts, donor_texts = map(list, zip(*(render(t, wording, order) for t in tuples)))
    bos = tok.token_to_id(BOS)

    def encode(batch: list[str]) -> list[list[int]]:
        return [[bos] + tok.encode(x, add_special_tokens=False).ids for x in batch]

    clean, donor = encode(texts), encode(donor_texts)
    lengths = {len(ids) for ids in clean + donor}
    if len(lengths) != 1:
        raise ValueError(f"unequal token lengths {sorted(lengths)} in {model_name}/{wording}/{order}")

    def name_ids(names: list[str]) -> torch.Tensor:
        ids = [tok.encode(" " + x, add_special_tokens=False).ids for x in names]
        return torch.tensor(ids).squeeze(1)

    return {
        "clean": torch.tensor(clean),
        "donor": torch.tensor(donor),
        "io_ids": name_ids([t.io for t in tuples]),
        "s_ids": name_ids([t.s for t in tuples]),
        "texts": texts,
        "donor_texts": donor_texts,
        "tuples": tuples,
    }
