"""Solver interface shared by all algorithms."""

from abc import ABC, abstractmethod


class Solver(ABC):
    """
    A solver owns the field state and knows how to advance it in time.

    Contract:
      - fields stay on the compute device between steps (no per-step
        host transfers);
      - `advance(n)` queues n leap-frog steps and returns without
        forcing a device sync;
      - `fields` exposes the device arrays by name for diagnostics and
        frame extraction.
    """

    name = "base"

    def __init__(self, grid, materials, source, boundary):
        self.grid = grid
        self.materials = materials
        self.source = source
        self.boundary = boundary
        self.step_index = 0

    @property
    @abstractmethod
    def fields(self) -> dict:
        """Name -> device array (e.g. {'Ez': ..., 'Hx': ..., 'Hy': ...})."""

    @abstractmethod
    def advance(self, n_steps: int) -> None:
        """Advance the state by n_steps leap-frog iterations."""
