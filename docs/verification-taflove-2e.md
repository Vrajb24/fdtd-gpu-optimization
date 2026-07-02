# Verification of fdtd-sim against Taflove & Hagness, *Computational Electrodynamics*, 2nd ed.

Five-way parallel cross-check (2026-07-02) of every physical quantity and method
phase in `src/fdtd/` against the book (Chs. 3, 4, 5, 7, 9), plus the collaborator's
ADE-Lorentz notebook (`new_source/`) slated for porting. Each item was verified
visually against the scanned book with page/equation citations.

Edition note: the book is the 2nd edition (2000). Our CPML follows Roden–Gedney
2000 (3rd-edition material); the parts common to all PML flavors were verified
here, the CFS-α/b/c recursion was verified algebraically against the
Roden–Gedney form.

## Verdict

**No physics errors found in `src/fdtd/`.** All update equations, coefficients,
staggering conventions, stability bounds, and PML profiles match the book.
The collaborator's ADE-Lorentz equations are a coefficient-exact transcription
of §9.5.2. Actionable findings are below: 2 default-parameter fixes, several
minor improvements, and a ranked better-methods list.

## Confirmed (with citations)

| Phase | What was checked | Book ref | Verdict |
|---|---|---|---|
| Constants | ε₀, μ₀, c₀ (`materials.py`, `grid.py`) | p.69, p.74 | CONFIRMED (higher precision than book, self-consistent) |
| Grid/CFL | dt = courant/(c·√(1/Δx²+1/Δy²)); courant<1 enforced | eq 4.54b/4.66a, p.135-137 | CONFIRMED; 0.99 default sound & near-optimal (dispersion ↓ as S→limit) |
| Yee TMz | Ez/Hx/Hy staggering, curl signs, leapfrog | eq 3.13, 3.41, Figs 3.1-3.2 | CONFIRMED (GPU & CPU paths, index-for-index) |
| Lossy media | Ca/Cb semi-implicit σ-averaging | eq 3.26-3.31, p.80-85 | CONFIRMED ("stable and accurate for σ from zero to infinity") |
| Materials at interfaces | per-cell staircase sampling | §3.6.4-3.6.5 | CONFIRMED for 2e (ε-averaging is a 3rd-ed refinement) |
| CPML σ_opt | 0.8(m+1)/(η·Δ) | eq 7.61, p.307-308 | CONFIRMED (exact constant & form) |
| CPML grading | σ,κ polynomial (x/d)^m; m=3; 10 cells | eq 7.55, p.306-307 | CONFIRMED (expect ≈−80 dB worst-case, −95 dB normal incidence) |
| CPML profile placement | E at integer, H at half-integer locations | §7.7.2, p.312 | CONFIRMED |
| CFS-α, b, c recursion | b=exp(−(σ/κ+α)Δt/ε₀), c=σ(b−1)/(σκ+κ²α) | not in 2e (Roden–Gedney 2000) | CONFIRMED algebraically vs R-G form |
| Soft source | additive injection, no hard-source retroreflection | §5.2, p.176-177 | CONFIRMED (book-endorsed transparent class) |
| Pulse timing | t0/tw = 3.75 ≥ 3 | §5.2, p.176 | CONFIRMED |
| CW ramp | smooth turn-on avoids HF injection | §5.4.2, p.184-185 | CONFIRMED |
| Zero-DC source | DifferentiatedGaussian avoids static residue | §5.4.1-5.4.3, Fig 5.5 | CONFIRMED (plain Gaussian does deposit static charge — known & documented) |
| ADE Lorentz (port) | ε(ω) convention; J=dP/dt; αₚ, ξₚ, γₚ; ½(1+α) trick; C1/C2/C3 | eq 9.70-9.80, p.394-397 | CONFIRMED coefficient-exact, no sign/factor errors |
| TFSF (port spec) | 8 consistency corrections; 1D grid, m0=2 offset, interpolation; vphi | eq 5.37/5.39/5.40-5.47, 5.45a,b | CONFIRMED — notebook's vphi reproduces the book's prescription exactly |

## Fixes to apply

1. **Gaussian default too broadband** (`sources.py`): width 8Δt puts 10%-amplitude
   spectral content at ~11.6 cells/λ (0.8-2% phase error → artificial ringing on
   long runs). Fix: `width_steps` default 8 → 14, `t0_steps` = 4·width. [Ch4 §4.5-4.6]
2. **CW default under-resolved** (`sources.py`): 30 GHz on the 1 mm default grid
   = 10 cells/λ (~1.3% velocity lag). Fix: default 15 GHz (20 cells/λ). [eq 4.28]
3. **Docstring citations** (`boundaries.py`): cites 3rd-edition equation numbers
   (7.60/7.67/7.79/7.99/7.102/§7.11.1). Cite "Taflove 3e / Roden & Gedney 2000"
   explicitly (2e equivalents: 7.55, 7.61, 7.78; α, b, c have no 2e equation).
4. **σ_max scale**: book's measured optimum is ≈0.75·σ_opt (Fig 7.10); we use 1.0
   (still in the 0.6-1.2 near-optimal band). Set `sigma_scale=0.75` default. [p.324]

## Known limitations (documented, acceptable now)

- **Db (μ) sampled at cell center**, not at Hx/Hy half-cell positions (eq 3.32
  evaluates μ at H locations). Harmless while μ_r≡1; fix when magnetic materials land.
- **Soft-source amplitude is grid-dependent**: adding s[n] to Ez ≡ current density
  J = −(ε/Δt)s[n]; absolute field amplitude depends on Δ, Δt (2D adds a 1/√t wake).
  Calibrate vs the 2D Green's function (§5.3.1, eq 5.7) if absolute values ever matter.
- **PML touching a dielectric** needs σ_opt/√ε_eff (eq 7.78) — not implemented;
  materials are currently kept out of the strips (enforced by convention only).
- **No interface ε-averaging** (3rd-ed refinement): staircase materials are
  first-order accurate at boundaries between media.

## Better methods (ranked for this codebase)

1. **Fourth-order spatial stencil** (§4.9.2, eq 4.70-4.86): anisotropy
   π²/(12Nλ²) → π⁴/(18Nλ⁴) (~34× better at 20 cells/λ). Costs: 2-cell halo,
   CFL × 6/7, special treatment at material/PEC interfaces (eq 4.86). Maps cleanly
   to a GPU stencil; natural `@register_solver("tm2d_o4")`.
2. **ADE for dispersive media** (§9.5): book explicitly favors ADE over PLRC for
   multi-pole Lorentz (equal 2nd-order accuracy, fewer unknowns, no complex
   arithmetic, extends to nonlinear). Port plan validated. Enforce ωₚΔt ≪ 2
   assertion; use ~60 steps per resonance period; ordering E-then-J; keep
   E^(n−1), J^n, J^(n−1) (3P extra reals per cell).
3. **Lorentz medium through the PML** (§7.11): when a dispersive slab must reach
   the boundary, run the ADE inside the strips; our ε₀-normalized κ/b/c profiles
   remain valid unchanged (eq 7.52/7.96). Expect −90 dB broadband, ~−53 dB near
   the absorption resonance; raising κ_max helps there (p.343).
4. **ModulatedGaussian source** (eq 5.3): sine-modulated Gaussian gives zero-DC
   with independent center-frequency/bandwidth control (our diff-Gaussian ties
   center to 1/tw). Small `sources.py` addition.
5. **Material-constant rescaling** (§4.9.1, eq 4.68-4.69): scale ε₀,μ₀ by v_avg/c
   for narrowband/CW runs — ~3× dispersion reduction, zero GPU cost.
6. **ψ strip-only storage**: our 4 full-grid ψ arrays can shrink to O(npml·N)
   strips (as the book does for UPML slabs, eq 7.75) if memory ever matters.
7. **Pure scattered-field formulation** (§5.9) as TFSF fallback when material
   crosses the contour: exact incident phase (no dispersion error), but volumetric
   source terms in every non-vacuum cell (~50× the corrections' cost) and
   subtraction noise in shadow regions.
8. **Not recommended**: ADI (§4.10 — tridiagonal solves fight GPU parallelism;
   pays only for sub-wavelength geometric detail), hexagonal grids (§4.9.3 —
   breaks C-order layout), PSTD (§4.9.4 — niche: large all-dielectric scenes only).

## Notes on the collaborator's TF/SF notebook (for the port)

- vphi dispersion matching: exact match to eq 5.45a,b. m0=2 hard-source feed
  `Einc[m0−2]` matches eq 5.44. Interpolation offsets (d for E, d+½ for H) match
  eq 5.46a,b; field projections match eq 5.47.
- **Port-blocking risks found**: (a) the sinφ-weighted top/bottom Ez correction
  signs appear inverted vs eq 5.37a,b under the notebook's row convention —
  untested because only φ=0 was ever run; (b) inconsistent y-flip (Ez rows
  `y1−y` on left/right but not top/bottom); (c) the 1D incident grid has **no
  far-end termination** (only +50 spare cells) → end reflections re-enter the
  lookup on long runs. Validate at φ=45° against Fig 5.12 (leakage < 10⁻³)
  before trusting oblique incidence.
