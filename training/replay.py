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
    columns[0] = np.unpackbits(columns[0], count=19, axis=-1).astype(np.int8)
    return list(zip(*columns))


def with_replay(data, history, window, rng):
    """All current samples plus up to 1/3 as many past samples, uniform across rounds."""
    if window <= 1:
        return data
    del history[:max(0, len(history)-window+1)]
    mixed = list(data)
    if history:
        budget = len(data)//3
        for i, old in enumerate(history):
            n = min(len(old), budget//len(history)+int(i < budget%len(history)))
            mixed.extend(old[j] for j in rng.choice(len(old), size=n, replace=False))
    history.append(data)
    return mixed
