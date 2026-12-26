import ast
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

class SourceSession:
    def __init__(self) -> None: ...
    @property
    def stats(self) -> dict[str, int | bool]: ...
    @property
    def reused_query(self) -> bool: ...
    def clear(self) -> None: ...
    def build(
        self,
        paths: Sequence[Path],
        root: Path | None,
        parse: Callable[[Path, bytes], tuple[str, ast.Module, str, bytes]],
        options: Mapping[str, Any],
    ) -> dict[str, Any] | str: ...

def build(
    paths: Sequence[Path],
    root: Path | None,
    parse: Callable[
        [Path], tuple[str, ast.Module] | tuple[str, ast.Module, str, bytes]
    ],
    options: Mapping[str, Any],
) -> dict[str, Any] | str: ...
def project(
    frontend: str, data: object, options: Mapping[str, Any]
) -> dict[str, Any] | str: ...
