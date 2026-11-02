"""Bounded host scheduling; GPU serialization remains owned by Runner."""

from concurrent.futures import ThreadPoolExecutor


def ordered_map(function, items, parallelism):
    items = list(items)
    if parallelism == 1:
        return [function(item) for item in items]
    with ThreadPoolExecutor(max_workers=parallelism) as pool:
        return list(pool.map(function, items))
