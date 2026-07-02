"""
Cross-compatibility rules between solvers, sources, boundaries, and
materials.

Every rule is a small function (config, materials) -> Issue|None.
`check_compatibility` runs them all; Simulation raises on errors unless
told otherwise, and the server exposes the same check at /api/check so
the UI can flag incompatible selections before a run starts.

Severity:
  error   — the combination is wrong (unimplemented or physically
            inconsistent); the run is refused.
  warning — legal but degraded accuracy / questionable physics; the run
            proceeds.
"""

from dataclasses import asdict, dataclass

import numpy as np

from .materials import MaterialGrid


@dataclass(frozen=True)
class Issue:
    severity: str      # "error" | "warning"
    code: str
    message: str

    def to_dict(self):
        return asdict(self)


class IncompatibleConfigError(ValueError):
    def __init__(self, issues):
        self.issues = issues
        super().__init__(
            "; ".join(i.message for i in issues if i.severity == "error")
        )


def _tfsf_rect(config):
    inset = (config.npml if config.boundary == "cpml" else 0) + 8
    return inset


# ---------------------------------------------------------------- rules

def _rule_lorentz_needs_ade(cfg, mat):
    if mat is not None and mat.has_lorentz and cfg.solver != "tm2d_lorentz":
        return Issue("error", "lorentz-solver",
                     f"Scene contains Lorentz dispersive media but solver "
                     f"'{cfg.solver}' has no ADE update — select solver "
                     f"'tm2d_lorentz'.")


def _rule_ade_without_lorentz(cfg, mat):
    if cfg.solver == "tm2d_lorentz" and (mat is None or not mat.has_lorentz):
        return Issue("warning", "ade-unused",
                     "Solver 'tm2d_lorentz' selected but no Lorentz media "
                     "in the scene — results are identical to 'tm2d' at "
                     "~2.5x the memory traffic.")


def _rule_o4_pec_obstacles(cfg, mat):
    if cfg.solver == "tm2d_o4" and mat is not None and mat.pec.any():
        return Issue("error", "o4-pec",
                     "Solver 'tm2d_o4' cannot handle PEC obstacles: the "
                     "wide 4th-order stencil reaches across thin PEC sheets "
                     "(fields would leak through). Use 'tm2d'.")


def _rule_o4_lorentz(cfg, mat):
    if cfg.solver == "tm2d_o4" and mat is not None and mat.has_lorentz:
        return Issue("error", "o4-lorentz",
                     "Solver 'tm2d_o4' has no ADE update for dispersive "
                     "media. Use 'tm2d_lorentz'.")


def _rule_o4_heterogeneous(cfg, mat):
    if cfg.solver == "tm2d_o4" and mat is not None and (
        np.ptp(mat.eps_r) > 0 or np.ptp(mat.sigma_e) > 0
    ):
        return Issue("warning", "o4-interfaces",
                     "Solver 'tm2d_o4' with heterogeneous materials: "
                     "accuracy degrades to ~2nd order at material "
                     "interfaces (Taflove 2e eq 4.86 smoothing not "
                     "implemented).")


def _rule_o4_tfsf(cfg, mat):
    if cfg.solver == "tm2d_o4" and cfg.source_type == "tfsf":
        return Issue("error", "o4-tfsf",
                     "TF/SF corrections are formulated for the 2nd-order "
                     "stencil; with 'tm2d_o4' the incident wave leaks into "
                     "the scattered-field region. Use solver 'tm2d' (or "
                     "'tm2d_lorentz').")


def _rule_tfsf_needs_square_cells(cfg, mat):
    if cfg.source_type == "tfsf" and abs(cfg.dx - cfg.dy) > 1e-15:
        return Issue("error", "tfsf-cells",
                     "TF/SF plane wave requires square cells (dx == dy).")


def _rule_tfsf_pec_boundary(cfg, mat):
    if cfg.source_type == "tfsf" and cfg.boundary == "pec":
        return Issue("warning", "tfsf-pec",
                     "TF/SF inside a closed PEC cavity: scattered waves "
                     "reflect off the walls and re-enter the total-field "
                     "region — fine for visualization, meaningless for "
                     "measurements. Use CPML for scattering runs.")


def _rule_tfsf_contour_vacuum(cfg, mat):
    if cfg.source_type != "tfsf" or mat is None:
        return None
    inset = _tfsf_rect(cfg)
    i0, i1 = inset, cfg.nx - 1 - inset
    j0, j1 = inset, cfg.ny - 1 - inset
    if i1 - i0 < 8 or j1 - j0 < 8:
        return Issue("error", "tfsf-size",
                     "Grid too small for the TF/SF rectangle at this PML "
                     "thickness.")
    ring = np.zeros(mat.grid.shape, dtype=bool)
    ring[i0 - 1 : i1 + 2, j0 - 1 : j1 + 2] = True
    ring[i0 + 1 : i1, j0 + 1 : j1] = False
    nonvac = (
        mat.pec[ring].any()
        or np.abs(mat.eps_r[ring] - 1.0).max() > 1e-12
        or np.abs(mat.sigma_e[ring]).max() > 0
        or np.abs(mat.mu_r[ring] - 1.0).max() > 1e-12
    )
    if nonvac:
        return Issue("error", "tfsf-contour",
                     "Material touches the TF/SF contour: the incident-field "
                     "corrections assume vacuum there and cancellation fails "
                     "(incident field leaks). Keep scatterers strictly "
                     "inside the rectangle, or use a point source.")


def _rule_dielectric_in_pml(cfg, mat):
    if cfg.boundary != "cpml" or mat is None:
        return None
    p = cfg.npml
    strips = np.zeros(mat.grid.shape, dtype=bool)
    strips[:p, :] = strips[-p:, :] = True
    strips[:, :p] = strips[:, -p:] = True
    lorentz_mask = np.zeros(mat.grid.shape, dtype=bool)
    for mask, _ in mat.lorentz:
        lorentz_mask |= mask
    static = (np.abs(mat.eps_r - 1.0) > 1e-12) & ~lorentz_mask
    if (static & strips).any() or (mat.sigma_e > 0)[strips].any():
        return Issue("warning", "pml-dielectric",
                     "Non-dispersive dielectric extends into the CPML "
                     "strips: sigma_opt lacks the 1/sqrt(eps_eff) factor "
                     "(Taflove 2e eq 7.78) — expect degraded absorption.")
    if (lorentz_mask & strips).any() and cfg.solver != "tm2d_lorentz":
        return Issue("error", "pml-lorentz",
                     "Lorentz medium reaches the CPML strips but the solver "
                     "does not run the ADE inside them — use 'tm2d_lorentz'.")


def _rule_gaussian_dc_cpml(cfg, mat):
    if cfg.source_type == "gaussian" and cfg.boundary == "cpml":
        return Issue("warning", "dc-residue",
                     "Plain Gaussian pulse has nonzero DC content and "
                     "deposits a static residue at the source point that "
                     "CPML cannot absorb (Taflove 2e Fig 5.5). Prefer "
                     "'diff_gaussian' or 'modulated'.")


def _rule_frequency_resolution(cfg, mat):
    f0 = (cfg.source_params or {}).get("frequency")
    if f0 is None and cfg.source_type in ("cw", "modulated"):
        f0 = 15.0e9  # source defaults
    if not f0:
        return None
    c0 = 2.99792458e8
    eps_max = 1.0 if mat is None else float(np.max(mat.eps_r))
    n_lam = (c0 / np.sqrt(eps_max) / f0) / max(cfg.dx, cfg.dy)
    if n_lam < 15.0:
        return Issue("warning", "resolution",
                     f"Only {n_lam:.1f} cells per wavelength at "
                     f"{f0 / 1e9:.1f} GHz (in the densest medium) — below "
                     f"the ~20 needed for <0.3% dispersion error. Lower the "
                     f"frequency or refine the grid.")


_RULES = [v for k, v in list(globals().items()) if k.startswith("_rule_")]


def check_compatibility(config, materials: MaterialGrid | None) -> list[Issue]:
    issues = [r(config, materials) for r in _RULES]
    issues = [i for i in issues if i is not None]
    order = {"error": 0, "warning": 1}
    return sorted(issues, key=lambda i: order[i.severity])
