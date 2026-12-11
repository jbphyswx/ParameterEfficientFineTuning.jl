"""
    VeRA(weights; rank, d_init, init, rng)

`ΔW = Λ_b·B·Λ_d·A` (VeRA, Kopiczko et al. 2024, arXiv:2310.11454) with `A ∈ R^{r×n_in,max}` and
`B ∈ R^{n_out,max×r}` frozen, drawn once from `init` (fan-in `n_in,max` and `r`), shared by every matrix and sliced
to `A[:, 1:n_in]`, `B[1:n_out, :]` as in PEFT, and trainable `b ∈ R^{n_out}`, `d ∈ R^r` per matrix. The reference
point is `b = 0`, `d = d_init`, so `∂ΔW/∂b ≠ 0` there. `θ` per matrix: `b` then `d`.
"""
struct VeRA{
    FT <: AbstractFloat,
    VN <: Collection{NTuple{2, Int}},
    VO <: Collection{Integer},
    M <: AbstractMatrix{FT},
} <: Adapter
    shapes::VN
    offsets::VO
    n::Int
    rank::Int
    d_init::FT
    A::M
    B::M
end

function VeRA(
    base::Collection{AbstractMatrix};
    rank::Integer,
    d_init::Real,
    init::FactorInit,
    rng::Random.AbstractRNG,
)
    rank >= 1 || throw(ArgumentError("rank must be ≥ 1"))
    shapes = array_shapes(base)
    FT = float_type(base)
    no_max, ni_max = maximum(first, shapes), maximum(last, shapes)
    A = array_like(first(base), draw_factor(rng, FT, init, rank, ni_max))
    B = array_like(first(base), draw_factor(rng, FT, init, no_max, rank))
    sizes = map(((no, _),) -> no + rank, shapes)
    return VeRA(shapes, block_offsets(sizes), sum(sizes), Int(rank), FT(d_init), A, B)
end

nparams(a::VeRA) = a.n
function reference_point(a::VeRA{FT}) where {FT}
    θ0 = zeros_like(a.A, FT, a.n)
    foreach_array((_, (no, _), o) -> fill!(view(θ0, (o + no + 1):(o + no + a.rank)), a.d_init), a.shapes, a.offsets)
    return θ0
end
segments(a::VeRA) =
    reduce(vcat, [[:b => (o + 1):(o + no), :d => (o + no + 1):(o + no + a.rank)] for (o, (no, _)) in zip(a.offsets, a.shapes)])

function workspace(a::VeRA{FT}, θ::AbstractVector) where {FT}
    T = promote_type(FT, eltype(θ))
    return (; Bb = similar(a.B, T, size(a.B)), Ad = similar(a.A, T, size(a.A)))
end

function add_delta!(out::Collection{AbstractMatrix}, a::VeRA, base::Collection{AbstractMatrix}, θ::AbstractVector, ws)
    check_inputs(a, out, base, θ)
    r, A, B = a.rank, a.A, a.B
    foreach_array(out, a.offsets) do _, W, o
        no, ni = size(W)
        Bb = view(ws.Bb, 1:no, :)
        Ad = view(ws.Ad, :, 1:ni)
        Bb .= view(θ, (o + 1):(o + no)) .* view(B, 1:no, :)
        Ad .= view(θ, (o + no + 1):(o + no + r)) .* view(A, :, 1:ni)
        LinearAlgebra.mul!(W, Bb, Ad, true, true)
    end
    return out
end
