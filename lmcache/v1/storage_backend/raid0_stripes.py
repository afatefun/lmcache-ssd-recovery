# SPDX-License-Identifier: Apache-2.0
"""Token-aligned RAID0 placement for LocalDiskBackend."""

from dataclasses import dataclass


SUPPORTED_STRIPE_TOKENS = frozenset((16, 32, 64, 128, 256, 512))


@dataclass(frozen=True)
class StripeFragment:
    path: str
    member: int
    start: int  # Token offset within the LMCache chunk.
    end: int


def stripe_ranges(
    chunk_start: int, chunk_tokens: int, stripe_tokens: int, members: tuple[int, ...]
) -> tuple[tuple[int, int, int], ...]:
    """Return (relative start, relative end, member) for a chunk."""
    if chunk_start < 0 or chunk_tokens <= 0 or not members:
        raise ValueError("invalid RAID0 placement inputs")
    if stripe_tokens not in SUPPORTED_STRIPE_TOKENS:
        raise ValueError("unsupported RAID0 stripe size")
    result: list[tuple[int, int, int]] = []
    offset = 0
    while offset < chunk_tokens:
        absolute = chunk_start + offset
        boundary = ((absolute // stripe_tokens) + 1) * stripe_tokens
        end = min(chunk_tokens, boundary - chunk_start)
        member = members[(absolute // stripe_tokens) % len(members)]
        result.append((offset, end, member))
        offset = end
    return tuple(result)
