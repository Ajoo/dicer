"""Named boundaries in fitted transformation sequences."""

from dataclasses import dataclass
from typing import Hashable


@dataclass(frozen=True)
class PipelineMark:
    name: Hashable


def check_mark_name(operations, name):
    hash(name)
    if any(isinstance(operation, PipelineMark) and operation.name == name
           for operation in operations):
        raise ValueError(f'Pipeline mark {name!r} already exists.')
