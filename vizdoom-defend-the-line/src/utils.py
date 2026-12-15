from pathlib import Path, PureWindowsPath


def to_portable_path(path: Path, base_dir: Path) -> str:
    """Return a forward-slash path relative to base_dir when possible."""
    resolved_path = path.resolve()
    resolved_base = base_dir.resolve()
    try:
        return resolved_path.relative_to(resolved_base).as_posix()
    except ValueError:
        return resolved_path.as_posix()


def resolve_stored_path(
    raw_path: str,
    base_dir: Path,
    *fallback_roots: Path,
    markers: tuple[str, ...] = ("runs/", "results/"),
) -> Path:
    """Resolve a stored relative, local absolute, or relocated path."""
    normalized = raw_path.strip().replace("\\", "/")
    candidate = Path(normalized)
    roots = (base_dir, *fallback_roots)
    is_absolute = candidate.is_absolute() or bool(PureWindowsPath(raw_path).drive)

    if not is_absolute:
        for root in roots:
            joined = root / candidate
            if joined.exists():
                return joined
        return base_dir / candidate

    if candidate.exists():
        return candidate

    lower = normalized.lower()
    for marker in markers:
        index = lower.find(marker.lower())
        if index != -1:
            suffix = normalized[index:]
            for root in roots:
                joined = root / suffix
                if joined.exists():
                    return joined

    return candidate
