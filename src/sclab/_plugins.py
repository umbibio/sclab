"""Shared helpers of the plugin registries (workflows, resources, readers,
plot presets, citations). Standard library only: plugins register on import."""

import sys


def caller_package(depth: int = 2) -> str | None:
    """The top-level package of the module ``depth`` frames up (2: the caller
    of the function calling this); None from ``__main__``."""
    name = sys._getframe(depth).f_globals.get("__name__", "__main__")
    return None if name == "__main__" else name.partition(".")[0]


def put(registry: dict, key, value, what: str) -> None:
    """``registry[key] = value``; the same value again is a no-op, another
    value under ``key`` raises ``ValueError``."""
    old = registry.get(key, value)
    if old != value:
        raise ValueError(
            f"Cannot register {what} {key!r}: another one is registered under "
            f"that name ({old!r}); choose another name, or unregister it first"
        )
    registry[key] = value
