"""The places of the cold experts in their arena (agx_offload.py), without vLLM for the unit tests."""


def runs(places: list[int]) -> list[tuple[int, int]]:
    """The runs of consecutive numbers (the first one and the end of each)."""
    out: list[tuple[int, int]] = []
    for i in sorted(places):
        if out and out[-1][1] == i:
            out[-1] = (out[-1][0], i + 1)
        else:
            out.append((i, i + 1))
    return out
