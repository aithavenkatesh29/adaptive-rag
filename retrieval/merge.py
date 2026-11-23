def merge(first, second, limit=10):
    seen, out = set(), []
    for h in first + second:
        if h["id"] not in seen:
            seen.add(h["id"])
            out.append(h)
    return out[:limit]