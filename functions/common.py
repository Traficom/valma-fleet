import numpy as np
import logging
from pathlib import Path
import json

logger = logging.getLogger(__name__)

def load_json(base_path, p, prints=True):
    path = Path(p)
    if path.is_absolute():
        src = path
    else:
        src = base_path.joinpath(p)

    if prints:
        logger.info(f'Import from {src}')

    with open(src) as f:
        json_data = json.load(f)

    return json_data

def create_output_path(output_dir, filename):
    output_dir = Path(output_dir)
    filename = str(filename).strip()

    if not filename:
        raise ValueError('Output filename cannot be empty')

    return output_dir / filename

def allocate_integer_counts(total: int, shares: dict, remainder_name: str | int | None = None) -> dict:
    total = int(total)

    if total <= 0:
        result = {name: 0 for name in shares}
        if remainder_name is not None:
            result[remainder_name] = 0
        return result

    clean_shares = {
        name: max(float(share), 0.0)
        for name, share in shares.items()
    }

    explicit_share = sum(clean_shares.values())

    if explicit_share > 1.0 + 1e-9:
        raise ValueError(f'Shares exceed 1.0: {explicit_share:.6f}')

    if remainder_name is not None:
        clean_shares[remainder_name] = max(0.0, 1.0 - explicit_share)
    elif not np.isclose(explicit_share, 1.0):
        raise ValueError(f'Shares must sum to 1.0 when no remainder_name, current sum: {explicit_share:.6f}')

    raw_counts = {name: total * share for name, share in clean_shares.items()}
    counts = {name: int(np.floor(raw_count)) for name, raw_count in raw_counts.items()}
    remaining = total - sum(counts.values())
    allocation_order = sorted(raw_counts, key=lambda name: raw_counts[name] - counts[name], reverse=True)
    for name in allocation_order[:remaining]:
        counts[name] += 1

    return counts