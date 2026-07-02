"""
Solver registry.

New algorithms (TE mode, 3D, dispersive-material ADE, higher-order
schemes, ...) register themselves by name and become available to the
Simulation facade, the server, and the frontend dropdown without any
other code changing:

    @register_solver("te2d")
    class TE2DSolver(Solver): ...
"""

_SOLVERS: dict[str, type] = {}


def register_solver(name: str):
    def deco(cls):
        cls.name = name
        _SOLVERS[name] = cls
        return cls

    return deco


def available_solvers() -> list[str]:
    return sorted(_SOLVERS)


def create_solver(name: str, *args, **kwargs):
    try:
        cls = _SOLVERS[name]
    except KeyError:
        raise ValueError(
            f"Unknown solver {name!r}; available: {available_solvers()}"
        ) from None
    return cls(*args, **kwargs)


from . import tm2d  # noqa: E402,F401  (registers "tm2d")
from . import tm2d_lorentz  # noqa: E402,F401  (registers "tm2d_lorentz")
from . import tm2d_o4  # noqa: E402,F401  (registers "tm2d_o4")
