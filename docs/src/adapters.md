# Adapters

Each entry gives the change the adapter makes to a weight `W₀` of shape `(n_out, n_in)`, the layout of `θ` for one such weight, and the point `θ₀ = reference_point(adapter)` at which nothing changes. With several arrays, the blocks are concatenated in the order of the arrays you passed. Matrices are stored column-major.

Constructors take the arrays to adapt as their first argument. Keyword arguments marked `rng` or `location_seed` fix the frozen random parts.

## In this package

### `Full`

```julia
PEFT.Full(arrays; names = fill(:W, length(arrays)))
```

A free additive change to every entry of every array: `W = W₀ + Δ`. No restriction on shape, so it works for vectors and higher-dimensional arrays too.

- `θ`: the entries of each array in column-major order, array after array.
- `θ₀ = 0`.
- Segments: one per array, labelled by `names`.

### `BitFit`

```julia
PEFT.BitFit(biases)
```

Additive updates to bias arrays only (Ben Zaken et al. 2022, [arXiv:2106.10199](https://arxiv.org/abs/2106.10199)). You pass only the bias arrays, which is what makes it BitFit. Mechanically it is `Full` with every segment named `:b`.

- `θ`: the entries of each bias in column-major order.
- `θ₀ = 0`.

### `RandomSubspace`

```julia
PEFT.RandomSubspace(arrays; dim, rng)
```

Trains in a random `dim`-dimensional subspace of the full parameter space (Li et al. 2018, [arXiv:1804.08838](https://arxiv.org/abs/1804.08838), Eq. 2). With `D` the total number of entries across the arrays, the change is `Δ = Pθ` where `P ∈ ℝ^{D×dim}` is a frozen Gaussian matrix whose columns are normalized to unit length, applied to the concatenated column-major entries of all arrays.

- `θ`: `dim` coefficients, in a single segment `:coefficients`.
- `θ₀ = 0`.
- `PEFT.projection(adapter)` returns `P` as a `D × dim` matrix.

`P` is dense, so the adapter stores `D × dim` numbers. That is the cost of a random subspace of a large model.

### `FourierFT`

```julia
PEFT.FourierFT(weights; n_frequency, alpha, location_seed)
```

The change is a sparse spectrum, inverted to weight space (FourierFT, Gao et al. 2024, [arXiv:2405.03003](https://arxiv.org/abs/2405.03003), following PEFT's `get_delta_weight`): `ΔW = α·Re(ifft2(F))`, where `F` is an `(n_out, n_in)` spectrum that is zero except at `n_frequency` locations, which hold the trainable coefficients `c`. For 0-based `p, q` and locations `(j_m, k_m)`:

```
ΔW[p, q] = α / (n_out·n_in) · Σₘ cₘ · cos(2π (p·jₘ/n_out + q·kₘ/n_in))
```

The locations are the first `n_frequency` entries of a random permutation of the `n_out·n_in` positions, seeded by `location_seed`. The same seed is used for every matrix, so matrices of the same shape share locations. Each weight must be a matrix, and `n_frequency` must be between `1` and `n_out·n_in`.

- `θ` per matrix: the `n_frequency` coefficients `c`.
- `θ₀ = 0`.
- `PEFT.locations(adapter)` returns, for each matrix, a `2 × n_frequency` array of 0-based `(row, column)` spectrum locations.

## Low-rank family (`LowRankAdaptation`)

These live in the `LowRankAdaptation` package, reachable as `PEFT.LowRankAdaptation`. They share two small pieces of configuration.

**Scaling** sets the factor `s` in `ΔW = s·B·A`:

| | `s` | Source |
|---|---|---|
| `StandardScaling()` | `α / r` | Hu et al. 2021, [arXiv:2106.09685](https://arxiv.org/abs/2106.09685) §4.1 |
| `RankStabilizedScaling()` | `α / √r` | rsLoRA, Kalajdzievski 2023, [arXiv:2312.03732](https://arxiv.org/abs/2312.03732) |

**Initialization** draws a random factor with `fan_in` columns:

| | Distribution |
|---|---|
| `KaimingUniformInit(a)` | uniform on `±√3·√(2/(1+a²))/√fan_in`, the torch `kaiming_uniform_(·, a)` rule. `a = √5` is the loralib/PEFT initialization of LoRA's `A`, with bound `1/√fan_in`. `a = 0` is PEFT's VeRA initialization, with bound `√(6/fan_in)`. |
| `GaussianInit(std)` | `N(0, std²)` entries |

Below, `r` is the rank, `A ∈ ℝ^{r×n_in}`, `B ∈ ℝ^{n_out×r}`.

### `LoRA`

```julia
LRA.LoRA(weights; rank, alpha, scaling, init, rng)
```

`ΔW = s·B·A` with both factors trainable (Hu et al. 2021).

- `θ` per matrix: `vec(A)`, then `vec(B)`.
- `θ₀`: `A` is the random draw `A₀`, and `B = 0`.
- Segments: `:A`, `:B` per matrix.

### `LoRAFA`

```julia
LRA.LoRAFA(weights; rank, alpha, scaling, init, rng)
```

`ΔW = s·B·A₀` with `A₀` frozen and only `B` trained (LoRA-FA, Zhang et al. 2023, [arXiv:2308.03303](https://arxiv.org/abs/2308.03303)).

- `θ` per matrix: `vec(B)`.
- `θ₀ = 0`.

### `LoRAXS`

```julia
LRA.LoRAXS(weights; rank, alpha, scaling)
```

`ΔW = s·Uᵣ·R·Σᵣ·Vᵣᵀ`, where `Uᵣ, Σᵣ, Vᵣ` come from the rank-`r` truncated SVD of the base weight and are frozen. Only the small matrix `R ∈ ℝ^{r×r}` is trained (LoRA-XS, Bałazy et al. 2024, [arXiv:2405.17604](https://arxiv.org/abs/2405.17604)), in the order of the reference implementation, with `Σᵣ` on the input side of `R`. There is no random draw; the basis comes from the weights.

- `θ` per matrix: `vec(R)`, `r²` numbers.
- `θ₀ = 0`.

### `PiSSA`

```julia
LRA.PiSSA(weights; rank, alpha, scaling)
```

Starts from the principal part of the weight (PiSSA, Meng et al. 2024, [arXiv:2404.02948](https://arxiv.org/abs/2404.02948)). From the rank-`r` truncated SVD, `A₀ = diag(√(σᵣ/s))·Vᵣᵀ` and `B₀ = Uᵣ·diag(√(σᵣ/s))`, as in PEFT's `pissa_init`, so that `s·B₀·A₀` is the principal part of the weight and the remainder `W_res = W − s·B₀·A₀` is frozen. Both factors are trained. The change added to `W` is `s·(B·A − B₀·A₀)`, so it is zero at the starting point.

- `θ` per matrix: `vec(A)`, then `vec(B)`.
- `θ₀ = (A₀, B₀)`.

### `DoRA`

```julia
LRA.DoRA(weights; rank, alpha, scaling, init, rng)
```

Splits the weight into a direction and a magnitude (DoRA, Liu et al. 2024, [arXiv:2402.09353](https://arxiv.org/abs/2402.09353)):

```
W′ = m ⊙ (W₀ + s·B·A) / ‖W₀ + s·B·A‖_row
```

The norm is taken over each output row of the `(n_out, n_in)` weight, as in PEFT (`linalg.norm(weight, dim=1)`). `m ∈ ℝ^{n_out}` is a trainable per-row magnitude. The change added to `W` is `W′ − W₀`, which depends on the base weights, so the `base` passed to `apply!` must be the weights the adapter was built from. Construction throws if any base row has zero norm.

- `θ` per matrix: `m`, then `vec(A)`, then `vec(B)`.
- `θ₀`: `m = ‖W₀‖_row`, `A = A₀`, `B = 0`.
- Segments: `:m`, `:A`, `:B` per matrix.

### `VeRA`

```julia
LRA.VeRA(weights; rank, d_init, init, rng)
```

`ΔW = Λ_b·B·Λ_d·A` (VeRA, Kopiczko et al. 2024, [arXiv:2310.11454](https://arxiv.org/abs/2310.11454)). `A` and `B` are frozen random matrices, drawn once and **shared by every matrix**; each weight uses the slice `A[:, 1:n_in]`, `B[1:n_out, :]`, as in PEFT, and the shared factors are sized to the largest `n_in` and `n_out` among the weights. Only the scaling vectors `b ∈ ℝ^{n_out}` and `d ∈ ℝ^r` are trained, per matrix.

- `θ` per matrix: `b`, then `d`.
- `θ₀`: `b = 0`, `d = d_init`. The change is zero because `b = 0`, while `d` is nonzero, so the gradient with respect to `b` is not zero at the starting point.
- Segments: `:b`, `:d` per matrix.

### `TiedLoRA`

```julia
LRA.TiedLoRA(weights; rank, alpha, scaling, trainable, init, rng)
```

`ΔW = s·Λ_v·B·Λ_u·A` (Tied-LoRA, Renduchintala et al. 2024, [arXiv:2311.09578](https://arxiv.org/abs/2311.09578), Eq. 1). `A` and `B` are **shared by every matrix**; each matrix has its own `u ∈ ℝ^r` and `v ∈ ℝ^{n_out}`. All matrices must have the same shape.

`trainable` is a `TiedLoRAComponents(A, B, u, v)` of four booleans selecting which pieces are trained; the rest stay at their initial values. The paper's TL₂ to TL₆, LoRA and VeRA configurations are choices of these four flags.

```julia
tc = LRA.TiedLoRAComponents(A = false, B = true, u = true, v = true)
```

Initialization follows the paper's Table 1: `A` is drawn from `init` and `u = 1`. If `v` is trained, `v = 0` and `B` is drawn from `init`. Otherwise, if `B` is trained, `B = 0` and `v = 1`. A configuration that trains neither `B` nor `v` (the paper's TL₁) would have `ΔW ≠ 0` at initialization, and is rejected, as is one with nothing trainable.

- `θ`: `vec(A)` if trained, `vec(B)` if trained (these are shared, so appear once), then for each matrix `u` if trained and `v` if trained.
- `θ₀`: the initial values above, restricted to the trained components.

### `TinyLoRA`

```julia
LRA.TinyLoRA(weights, groups; rank, u, projection_init, rng)
```

An extremely small parameterization (TinyLoRA, Morris et al. 2026, [arXiv:2602.04118](https://arxiv.org/abs/2602.04118)):

```
ΔW = Uᵣ · Σᵣ · (Σₖ vₖ Pₖ) · Vᵣᵀ
```

`Uᵣ, Σᵣ, Vᵣ` is the frozen rank-`r` truncated SVD of the base weight. The `Pₖ ∈ ℝ^{r×r}`, `k = 1…u`, are fixed random matrices drawn per weight from `projection_init`. The trainable vector `v ∈ ℝ^u` is **shared by every matrix in a group**.

`groups` is a vector of vectors of indices into `weights`, and it must partition them: every weight in exactly one group. For example `[[1, 2], [3]]` shares one `v` between the first two weights and gives the third its own.

- `θ`: each group's `v`, in the order of `groups`. Total length `u × length(groups)`.
- `θ₀ = 0`.
- Segments: one `:v` per group.
