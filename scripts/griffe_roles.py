"""Griffe extension: turn Sphinx roles in docstrings into links the docs site understands."""

from __future__ import annotations

import re
from typing import Any

import griffe

_ROLE = re.compile(r":(?:func|class|meth|mod):`([^`]+)`")


def _link(match: re.Match[str], obj: griffe.Object) -> str:
    target = match.group(1)
    name = target.rsplit(".", 1)[-1]
    if target == "custlytics.rfm":  # the function shares its name with its module
        target = "custlytics.rfm.rfm"
    if "." not in target:  # relative to the module, or to the class for methods
        scope: Any = obj
        while scope is not None:
            if target in scope.all_members:
                return f"[`{name}`][{scope.path}.{target}]" if scope.is_module else f"`{name}`"
            scope = scope.parent
    return f"[`{name}`][{target}]"


class SphinxRoles(griffe.Extension):
    def on_object(self, *, obj: griffe.Object, **kwargs: Any) -> None:
        if obj.docstring:
            obj.docstring.value = _ROLE.sub(lambda m: _link(m, obj), obj.docstring.value)
