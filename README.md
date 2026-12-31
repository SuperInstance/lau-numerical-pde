# lau-numerical-pde

Version: 0.1.0

Finite-difference helpers and small PDE solvers in Rust: 1D heat, 1D wave, 2D Poisson, 1D and 2D advection-diffusion, boundary-condition types, error-analysis utilities, and a 1D field wrapper that reuses the heat and advection-diffusion steppers.

Heat and wave solvers are 1D. Poisson is 2D. Advection-diffusion is the only time-dependent solver with a 2D path. There is no 3D solver and no Navier–Stokes solver.

## Modules

| Module | What the source actually provides |
|---|---|
| `finite_diff` | Uniform `Grid1D` / `Grid2D`; central, forward, and backward first derivatives; second-order and fourth-order second derivatives; 2D Laplacian |
| `heat` | 1D Forward Euler, Backward Euler, and Crank–Nicolson |
| `wave` | 1D leapfrog, plus a method named `LaxWendroff` that is leapfrog plus a constant dissipation term |
| `poisson` | 2D Jacobi, Gauss–Seidel, and SOR |
| `advection_diffusion` | 1D and 2D explicit upwind advection plus central diffusion |
| `boundary` | `Dirichlet`, `Neumann`, `Periodic` pairs and apply helpers |
| `error_analysis` | RMS / max / L1 errors, convergence order, Richardson helpers, total variation |
| `agent_field` | 1D scalar field statistics and a stepper that calls 1D heat or 1D advection-diffusion |

Crate-root re-exports from `src/lib.rs`:

```rust
pub use boundary::{BoundaryCondition, BoundaryPair1D, BoundaryPair2D};
pub use finite_diff::{Grid1D, Grid2D, FiniteDiff};
pub use heat::HeatSolver;
pub use wave::WaveSolver;
pub use poisson::PoissonSolver;
pub use advection_diffusion::AdvectionDiffusionSolver;
pub use error_analysis::ErrorAnalysis;
```

`HeatMethod`, `WaveMethod`, and `PoissonMethod` live on their modules. They are not re-exported at the crate root.

## Install

```toml
[dependencies]
lau-numerical-pde = "0.1.0"
```

Or as a git dependency:

```toml
[dependencies]
lau-numerical-pde = { git = "https://github.com/SuperInstance/lau-numerical-pde" }
```

`Cargo.toml` sets edition 2021.

### Dependencies

| Crate | Role in this source |
|---|---|
| `nalgebra` 0.33 | Dense `DMatrix` / `LU` for implicit heat steps |
| `serde` 1 with `derive` | `Serialize` / `Deserialize` on grids and boundary types |
| `num-traits` 0.2 | Listed in `Cargo.toml`. No `.rs` file in this crate mentions `num_traits`. |
| `approx` 0.5 | Dev-dependency used by tests |

Solver structs themselves are not marked serializable. Grids and boundary types are.

## Quick start

### Heat equation (explicit)

```rust
use lau_numerical_pde::{Grid1D, HeatSolver, BoundaryPair1D};
use lau_numerical_pde::heat::HeatMethod;

let grid = Grid1D::new(0.0, 1.0, 51);
let alpha = 0.01;
let bc = BoundaryPair1D::dirichlet(0.0, 0.0);
let solver = HeatSolver::new(grid, alpha, bc, HeatMethod::ForwardEuler);

let u0: Vec<f64> = (0..solver.grid.n)
    .map(|i| (std::f64::consts::PI * solver.grid.x(i)).sin())
    .collect();

let dt = solver.max_stable_dt() * 0.8;
let u_final = solver.solve_final(&u0, dt, 200);
```

### Heat equation (implicit)

```rust
use lau_numerical_pde::heat::HeatMethod;

let solver = HeatSolver::new(grid, alpha, bc, HeatMethod::CrankNicolson);
let u_final = solver.solve_final(&u0, 0.1, 10);
```

`is_stable` returns `true` for every `dt` when the method is Backward Euler or Crank–Nicolson. That is a predicate on the method enum. `max_stable_dt` always returns the Forward Euler value `0.5 * dx² / α`, including when the solver was built with an implicit method.

### Wave equation

```rust
use lau_numerical_pde::{WaveSolver, Grid1D, BoundaryPair1D};
use lau_numerical_pde::wave::WaveMethod;

let grid = Grid1D::new(0.0, 1.0, 101);
let solver = WaveSolver::new(
    grid,
    1.0,
    BoundaryPair1D::dirichlet(0.0, 0.0),
    WaveMethod::Leapfrog,
);

let n = solver.grid.n;
let u0: Vec<f64> = (0..n).map(|i| (std::f64::consts::PI * solver.grid.x(i)).sin()).collect();
let v0 = vec![0.0; n];

let dt = solver.max_stable_dt() * 0.5;
let history = solver.solve(&u0, &v0, dt, 100);
let energy = solver.energy(&history[50], &history[49], dt);
```

`u0` and `v0` must have length `grid.n`, including boundary points.

### Poisson equation (2D)

```rust
use lau_numerical_pde::{PoissonSolver, Grid2D, BoundaryPair2D};
use lau_numerical_pde::poisson::PoissonMethod;

let grid = Grid2D::new(0.0, 1.0, 41, 0.0, 1.0, 41);
let bc = BoundaryPair2D::dirichlet_2d(0.0, 0.0, 0.0, 0.0);
let omega = PoissonSolver::optimal_sor_omega(41, 41);
let solver = PoissonSolver::new(grid, bc, PoissonMethod::SOR(omega))
    .with_tolerance(1e-8);

// f is ny × nx, including boundary rows/columns. Boundary values of f are ignored.
let f = vec![vec![0.0; 41]; 41];
let result = solver.solve(&f, None);
println!("converged: {}, iterations: {}", result.converged, result.iterations);
```

The discrete equation is `-∇²u = f` on interior nodes.

### Advection-diffusion (1D)

```rust
use lau_numerical_pde::{AdvectionDiffusionSolver, Grid1D, BoundaryPair1D};

let grid = Grid1D::new(0.0, 1.0, 201);
let solver = AdvectionDiffusionSolver::new(grid, 1.0, 0.01, BoundaryPair1D::periodic());

let u0: Vec<f64> = (0..solver.grid.n)
    .map(|i| (-((solver.grid.x(i) - 0.5).powi(2)) / (2.0 * 0.05 * 0.05)).exp())
    .collect();
let dt = solver.max_stable_dt() * 0.5;
let u_final = solver.solve_final(&u0, dt, 100);
```

2D stepping is `AdvectionDiffusionSolver::solve_2d(...)`. The 1D constructor stores a scalar velocity and a scalar diffusion coefficient.

### Field wrapper

```rust
use lau_numerical_pde::finite_diff::Grid1D;
use lau_numerical_pde::boundary::BoundaryPair1D;
use lau_numerical_pde::agent_field::{AgentField, InformationDiffusion};

let grid = Grid1D::new(0.0, 1.0, 101);
let field = AgentField::gaussian(grid, 0.5, 1.0, 0.1);
println!("initial consensus: {}", field.consensus());

let diffusion = InformationDiffusion::new(0.01, BoundaryPair1D::periodic());
let dt = 0.4 * field.grid.dx * field.grid.dx / diffusion.diffusion_rate;
let ttc = diffusion.time_to_consensus(&field, dt, 0.01, 10000);
println!("steps to consensus: {:?}", ttc);
```

`AgentField` stores a `Vec<f64>` on `Grid1D`. `InformationDiffusion::step` runs one Forward Euler heat step when `bias` is ~0, otherwise one 1D advection-diffusion step.

### Error analysis

```rust
use lau_numerical_pde::ErrorAnalysis;

let l2 = ErrorAnalysis::l2_error(&numerical, &exact, dx);
let linf = ErrorAnalysis::linf_error(&numerical, &exact);
let order = ErrorAnalysis::convergence_order(&errors);
let improved = ErrorAnalysis::richardson_extrapolation(&u_h, &u_h2, 2.0);
```

## API notes

### Grids and operators

`Grid1D::new(x_min, x_max, n)` requires `n >= 2` and sets `dx = (x_max - x_min) / (n - 1)`. `Grid2D` does the same in each direction.

| Operator | Interior stencil | Boundary handling in this source |
|---|---|---|
| `d1_central` | `(u[i+1] - u[i-1]) / (2 dx)` | forward at `i = 0`, backward at `i = n-1` |
| `d1_forward` | `(u[i+1] - u[i]) / dx` | last entry copies the previous forward value |
| `d1_backward` | `(u[i] - u[i-1]) / dx` | first entry copies the next backward value |
| `d2_central` | `(u[i+1] - 2u[i] + u[i-1]) / dx²` | endpoints stay 0 |
| `d2_central_4th` | 5-point stencil | written only for `i` in `2..n-2`; other entries stay 0 |
| `laplacian_2d` | 5-point sum of 1D second differences | boundary ring stays 0 |

`truncation_error_d2` evaluates the second-difference of an exact function into an unused local, then estimates a truncation size from a fourth-difference of that same exact function.

### Boundary conditions

`BoundaryCondition` is `Dirichlet(f64)`, `Neumann(f64)`, or `Periodic`. `BoundaryPair1D` stores left and right values. Helpers include `dirichlet`, `neumann`, `periodic`, and `mixed_dirichlet_neumann`. `BoundaryPair2D` stores an x-pair and a y-pair.

`apply_bc_1d` treats its input as interior values and returns a vector of length `n+2`. Left Neumann writes `full[0] = full[1] - dx * flux`. Right Neumann writes `full[n+1] = full[n] + dx * flux`.

`apply_bc_2d` also pads an interior grid. `apply_bc_2d_mut` writes onto a full grid that already includes boundary nodes. Those two helpers use different array conventions.

Solvers do not all share one Neumann rule:

- Wave, advection-diffusion, and Poisson left Neumann: `u[0] = u[1] - dx * flux`.
- Heat post-step overwrite, left Neumann: `u[0] = u[1] + dx * flux`.
- Heat implicit assembly uses a ghost-point adjustment on the first and last interior rows.

`src/boundary.rs` contains 0 test functions.

### Heat (`u_t = α u_xx`)

| Method | `is_stable` | Time / space comment in source |
|---|---|---|
| `ForwardEuler` | `r ≤ 0.5` with `r = α dt / dx²` | explicit update on interior nodes |
| `BackwardEuler` | always `true` | dense LU solve of a tridiagonal system stored densely |
| `CrankNicolson` | always `true` | dense LU solve each step |

Forward Euler checks `u0.len() == grid.n`. Backward Euler and Crank–Nicolson index `u[1..=ni]` with no length assert. Each implicit step clones the matrix and factors it again with `LU::new`. Storage is dense `DMatrix`, not a packed tridiagonal type. `build_implicit_system` takes an unused `_weight` argument.

### Wave (`u_tt = c² u_xx`)

Leapfrog uses the three-level stencil

`u^{n+1}_i = 2 u^n_i - u^{n-1}_i + r² (u^n_{i+1} - 2 u^n_i + u^n_{i-1})`

with `r = c dt / dx`. The first step is the Taylor start

`u^1_i = u^0_i + dt v^0_i + ½ dt² c² (u_xx)^0_i`.

`is_stable` is `c dt / dx ≤ 1`. `energy` estimates `½ ∫ (u_t² + c² u_x²) dx` from two time levels.

The method named `LaxWendroff` does not implement the Lax–Wendroff scheme. After the same Taylor start, each later step computes the leapfrog value and adds

`eps_diss * (u[i+1] - 2 u[i] + u[i-1])`

with `eps_diss = 0.01`. That coefficient does not depend on `dx`, `dt`, or the CFL number. Comments in `src/wave.rs` describe the update as leapfrog plus dissipation.

### Poisson (`-∇²u = f`)

Jacobi updates from a cloned previous grid. Gauss–Seidel and SOR write in place in lexicographic order. Default tolerance is `1e-8`; default iteration cap is 10_000.

`optimal_sor_omega(nx, ny)` returns

`2 / (1 + sqrt(1 - ρ²))` with `ρ = max(cos(π/nx), cos(π/ny))`.

`jacobi_spectral_radius` returns `(dx² cos(π/nx) + dy² cos(π/ny)) / (dx² + dy²)`.

### Advection-diffusion

1D and 2D steppers use explicit Euler, upwind advection, and central diffusion. 1D stability requires `|v| dt / dx ≤ 1` and `D dt / dx² ≤ 0.5`. `max_stable_dt` divides by `|velocity|` and by `diffusion`. With either value zero that term becomes infinite rather than an error, so the returned bound comes from the other term alone.

`peclet` returns `|v| dx / D`.

### Field metrics

`consensus` returns `1` when the value range is ~0; otherwise `1 - min(1, std_dev / (range/2))`. `total_mass` is `sum(values) * dx`, including both endpoints.

### Error helpers

`l2_error` returns the RMS value `(sum e_i² / n)^{1/2}`. The `dx` argument cancels. `l1_error` returns `sum |e_i| * dx`. `linf_error` returns the maximum absolute error.

`richardson_extrapolation` zips the two slices and stops at the shorter length. `convergence_study` reports `sqrt(Σ e_i²)` with no `/n` and no `dx`.

## Tests

The source defines 76 `#[test]` functions:

| File | Test functions |
|---|---|
| `src/finite_diff.rs` | 9 of 76 |
| `src/heat.rs` | 12 of 76 |
| `src/wave.rs` | 9 of 76 |
| `src/poisson.rs` | 11 of 76 |
| `src/advection_diffusion.rs` | 8 of 76 |
| `src/agent_field.rs` | 12 of 76 |
| `src/error_analysis.rs` | 15 of 76 |
| `src/boundary.rs` | 0 of 76 |
| `src/lib.rs` | 0 of 76 |

There is no `tests/` directory. The table counts `#[test]` functions in the source.

Several named tests check a weaker property than the name suggests. Examples counted from the assert bodies:

- 2 of 12 heat tests call `is_stable(100.0)` and never run a solve.
- 2 of 12 heat tests compute a convergence helper and assert only `order > 0.5`. The helper divides `log2(e_coarse/e_fine)` by 2.
- 1 of 9 wave tests runs `WaveMethod::LaxWendroff` and checks only that Dirichlet endpoints stay 0.
- 1 of 9 wave tests compares leapfrog energy at step 1 and step 50 with `epsilon = 0.1`.
- 1 of 11 Poisson tests uses Neumann data and asserts only `iterations > 0`.
- 0 of 8 advection-diffusion tests call `solve_2d`.
- 1 of 8 advection-diffusion tests is named `test_ad_convergence` and asserts only that maxima are finite and `≥ 0`.
- 1 of 12 field tests is named `test_diffusion_convergence_order` and asserts only that maxima are finite.

Error-analysis tests exercise the helpers on synthetic arrays. They do not attach those helpers to heat, wave, or Poisson output.

## Limits

- Implicit heat uses `nalgebra` dense LU. Linear algebra for those steps comes from that dependency.
- `WaveMethod::LaxWendroff` is leapfrog plus `0.01` times the second difference.
- Neumann enforcement is inconsistent across solvers, and the heat left-edge sign differs from `boundary.rs`.
- Heat, wave, and the field wrapper are 1D. Poisson is 2D iterative. Advection-diffusion has a 2D stepper with 0 tests.
- `num-traits` is an unused declared dependency.
- Boundary helpers have 0 tests. Two 2D apply helpers use different padding conventions.
- There is no 3D PDE, no unstructured mesh, and no Navier–Stokes solver.
- CI in `.github/workflows/ci.yml` runs `cargo clippy -- -D warnings`.

## Proving ground

Measured on the ProArt proving ground, 2026-12-29:

- cargo test on ProArt (CARGO_BUILD_JOBS=2): 76 passed, 0 failed.
- cargo clippy --all-targets: rc=0, 22 warning lines.
- no example/bench in repo; test counts above are the measured record.

Re-run on 2026-12-30 while reviewing this README: cargo test gave 76 passed, 0 failed, and 0 doc-tests; cargo clippy --all-targets gave rc=0 with 22 warning lines. Same numbers.

## License

MIT
