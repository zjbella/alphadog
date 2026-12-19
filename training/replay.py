"""Lossless replay storage and uniform sampling across recent rounds."""
import io

import numpy as np


def pack_round(data):
    # Only binary input planes are bit-packed. Store policy/targets losslessly.
    columns = [np.stack(c) for c in zip(*data)]
    columns[0] = np.packbits(columns[0], axis=-1)
    blob = io.BytesIO()
    np.savez_compressed(blob, *columns)
    return blob.getvalue()


def unpack_round(blob):
    with np.load(io.BytesIO(blob), allow_pickle=False) as packed:
        columns = [packed[key] for key in packed.files]
    size = int(columns[0].shape[-2])
    columns[0] = np.unpackbits(columns[0], count=size, axis=-1).astype(np.int8)
    return list(zip(*columns))


def with_replay(data, history, window, rng, ratio=1.5):
    """All current samples plus up to ratio*len(data) past samples, balanced across rounds."""
    if window <= 1:
        return data
    del history[:max(0, len(history)-window+1)]
    mixed = list(data)
    if history and ratio > 0:
        remaining = int(round(len(data) * ratio))
        for idx, old in enumerate(history):
            left_rounds = len(history) - idx
            want = remaining // left_rounds + int(idx < remaining % left_rounds)
            n = min(len(old), want)
            if n > 0:
                mixed.extend(old[j] for j in rng.choice(len(old), size=n, replace=False))
                remaining -= n
    history.append(data)
    return mixed
