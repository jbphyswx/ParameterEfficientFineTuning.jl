"""
    DoRA(weights; rank, alpha, scaling, init, rng)

`W' = m ⊙ (W₀ + s·B·A) / ‖W₀ + s·B·A‖_row` (DoRA, Liu et al. 2024, arXiv:2402.09353), the norm taken over each
output row of the `(n_out, n_in)` weight as in PEFT (`linalg.norm(weight, dim=1)`), with `m ∈ R^{n_out}`,
`A ∈ R^{r×n_in}`, `B ∈ R^{n_out×r}` trainable. The reference point is `m = ‖W₀‖_row`, `A = A₀` drawn from `init`,
`B = 0`. The change added to `W` is `W' − W₀`, which depends on the base weights. `θ` per matrix: `m`, `vec(A)`,
`vec(B)`, column-major.
"""
struct DoRA{
    FT <: AbstractFloat,
    VN <: Collection{NTuple{2, Int}},
    VO <: Collection{Integer},
    VM <: Collection{AbstractMatrix{FT}},
    VV <: Collection{AbstractVector{FT}},
} <: Adapter
    shapes::VN
    offsets::VO
    n::Int
    rank::Int
    scale::FT
    A0::VM
    m0::VV
end

"""Euclidean norms of the rows of `W0` in `FT`, in an array like `W0`."""
function row_norms(::Type{FT}, W0::AbstractMatrix) where {FT <: AbstractFloat}
    m = similar(W0, FT, size(W0, 1), 1)
    sum!(x -> abs2(FT(x)), m, W0)
    return vec(m .= sqrt.(m))
end

function DoRA(
    base::Collection{AbstractMatrix};
    rank::Integer,
    alpha::Real,
    scaling::LoRAScaling,
    init::FactorInit,
    rng::Random.AbstractRNG,
)
    rank >= 1 || throw(ArgumentError("rank must be ≥ 1"))
    shapes = array_shapes(base)
    FT = float_type(base)
    A0 = map(W -> array_like(W, draw_factor(rng, FT, init, rank, size(W, 2))), base)
    m0 = map(W0 -> row_norms(FT, W0), base)
    any(any(iszero, m) for m in m0) && throw(ArgumentError("DoRA needs every base row to have nonzero norm"))
    sizes = map(((no, ni),) -> no + rank * (no + ni), shapes)
    return DoRA(shapes, block_offsets(sizes), sum(sizes), Int(rank), lora_scale(scaling, FT(alpha), rank), A0, m0)
end

nparams(a::DoRA) = a.n
function reference_point(a::DoRA{FT}) where {FT}
    θ0 = zeros_like(first(a.A0), FT, a.n)
    foreach_array(a.m0, a.A0, a.offsets) do _, m0, A0, o
        copyto!(θ0, o + 1, m0, 1, length(m0))
        copyto!(θ0, o + length(m0) + 1, A0, 1, length(A0))
    end
    return θ0
end
segments(a::DoRA) = reduce(
    vcat,
    [
        [
            :m => (o + 1):(o + no),
            :A => (o + no + 1):(o + no + a.rank * ni),
            :B => (o + no + a.rank * ni + 1):(o + no + a.rank * (ni + no)),
        ] for (o, (no, ni)) in zip(a.offsets, a.shapes)
    ],
)

function workspace(a::DoRA{FT}, θ::AbstractVector) where {FT}
    T = promote_type(FT, eltype(θ))
    no_max, ni_max = maximum(first, a.shapes), maximum(last, a.shapes)
    return (; V = similar(first(a.A0), T, no_max, ni_max), nrm = similar(first(a.A0), T, no_max, 1))
end

function add_delta!(out::Collection{AbstractMatrix}, a::DoRA, base::Collection{AbstractMatrix}, θ::AbstractVector, ws)
    check_inputs(a, out, base, θ)
    r, s = a.rank, a.scale
    foreach_array(out, base, a.offsets) do _, W, W0, o
        no, ni = size(W)
        V = view(ws.V, 1:no, 1:ni)
        nrm = view(ws.nrm, 1:no, :)
        V .= W0
        LinearAlgebra.mul!(V, param_block(θ, o + no + r * ni, no, r), param_block(θ, o + no, r, ni), s, true)
        sum!(abs2, nrm, V)
        W .+= (view(θ, (o + 1):(o + no)) ./ sqrt.(nrm)) .* V .- W0
    end
    return out
end
