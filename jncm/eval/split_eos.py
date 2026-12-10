"""The ``split_eos`` diagnostic score (SPEC 6.1 v1.10, 10.8 (c); TASKS E11 B5).

The 6.1 headline score decodes each 128-id sample as one text. The dataset
tokenizer drops ``<eos>`` when decoding, so a sample that crosses a story
boundary is scored as two stories glued together (QUESTIONS Q22 item 11).
``split_eos`` instead splits each sample's dataset ids at every EOS, drops pad,
decodes every non-empty piece on its own and scores each piece as a separate
GPT-2 text (its first GPT-2 token unscored, as for a whole sample).
Gen PPL = exp(token-weighted mean NLL over the scored tokens of all pieces).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from jncm.eval.genppl import gen_ppl

EOS_TOKEN = "<eos>"
PAD_TOKEN = "<pad>"


def special_token_ids(tokenizer_json: str | Path) -> tuple[int, int]:
    """``(eos_id, pad_id)`` of the dataset tokenizer (SPEC 3: ``<eos>``, ``<pad>``).

    Raises:
        FileNotFoundError: the tokenizer file is missing.
        ValueError: the tokenizer has no ``<eos>`` or no ``<pad>`` token.
    """
    from tokenizers import Tokenizer

    path = Path(tokenizer_json)
    if not path.exists():
        raise FileNotFoundError(f"dataset tokenizer not found at {path}")
    tokenizer = Tokenizer.from_file(str(path))
    eos_id = tokenizer.token_to_id(EOS_TOKEN)
    pad_id = tokenizer.token_to_id(PAD_TOKEN)
    if eos_id is None:
        raise ValueError(f"{path} has no {EOS_TOKEN} token")
    if pad_id is None:
        raise ValueError(f"{path} has no {PAD_TOKEN} token")
    return int(eos_id), int(pad_id)


def split_at_eos(ids: Sequence[int], *, eos_id: int, pad_id: int) -> list[list[int]]:
    """Split one sample's dataset ids at every EOS and drop pad.

    Args:
        ids: Dataset token ids of one sample, length L.
        eos_id: The EOS id (a split point, never part of a piece).
        pad_id: The pad id (dropped wherever it appears).

    Returns:
        The non-empty pieces, in order. A sample of only EOS and pad has none.
    """
    if int(eos_id) == int(pad_id):
        raise ValueError(f"eos_id and pad_id must differ, both are {eos_id}")
    pieces: list[list[int]] = []
    current: list[int] = []
    for token in ids:
        token = int(token)
        if token == eos_id:
            if current:
                pieces.append(current)
            current = []
        elif token != pad_id:
            current.append(token)
    if current:
        pieces.append(current)
    return pieces


def split_eos_metrics(
    id_lists: Sequence[Sequence[int]],
    *,
    decode_fn: Callable[[list[int]], str],
    scorer: Any,
    eos_id: int,
    pad_id: int,
) -> dict[str, float]:
    """The ``split_eos`` Gen PPL of one seed's samples and their mean EOS count.

    Args:
        id_lists: One list of dataset ids per sample (``n_samples`` x L).
        decode_fn: Dataset-token decoder (ids -> text).
        scorer: A GPT-2 scorer as for :func:`jncm.eval.genppl.gen_ppl`.
        eos_id: The dataset tokenizer's EOS id.
        pad_id: The dataset tokenizer's pad id.

    Returns:
        ``{"ppl_split_eos": ..., "eos_per_sample": ...}``. The Gen PPL is NaN when
        no piece has a scored token (as :func:`gen_ppl` for empty input).
    """
    if not id_lists:
        raise ValueError("split_eos needs at least one sample")
    texts: list[str] = []
    eos_counts: list[int] = []
    for ids in id_lists:
        eos_counts.append(sum(1 for token in ids if int(token) == int(eos_id)))
        texts.extend(decode_fn(piece) for piece in split_at_eos(ids, eos_id=eos_id, pad_id=pad_id))
    return {
        "ppl_split_eos": gen_ppl(texts, scorer),
        "eos_per_sample": float(np.mean(eos_counts)),
    }
