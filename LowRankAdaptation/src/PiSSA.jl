"""
    PiSSA(weights; rank, alpha, scaling)

`W = W_res + s·B·A` (PiSSA, Meng et al. 2024, arXiv:2404.02948) with, from the rank-`r` truncated SVD of the
base `W`, `A₀ = diag(√(σ_r/s))·V_rᵀ` and `B₀ = U_r·diag(√(σ_r/s))` as in PEFT's `pissa_init`, so `s·B₀·A₀`
is the principal part and `W_res = W − s·B₀·A₀` is frozen. Both factors are trainable and the reference point
is `(A₀, B₀)`. The change added to `W` is `s·(B·A − B₀·A₀)`. `θ` per matrix: `vec(A)` then `vec(B)`,
column-major.
"""
struct PiSSA{
    FT <: AbstractFloat,
    VN <: Collection{NTuple{2, Int}},
    VO <: Collection{Integer},
    VM <: Collection{AbstractMatrix{FT}},
} <: Adapter
    shapes::VN
    offsets::VO
    n::Int
    rank::Int
    scale::FT
    A0::VM
    B0::VM
end

function PiSSA(base::Collection{AbstractMatrix}; rank::Integer, alpha::Real, scaling::LoRAScaling)
    shapes = array_shapes(base)
    FT = float_type(base)
    sc = lora_scale(scaling, FT(alpha), rank)
    factors = map(W -> truncated_svd(FT, W, rank), base)
    A0 = map(((_, σ, V),) -> sqrt.(σ ./ sc) .* permutedims(V), factors)
    B0 = map(((U, σ, _),) -> U .* permutedims(sqrt.(σ ./ sc)), factors)
    sizes = map(((no, ni),) -> rank * (no + ni), shapes)
    return PiSSA(shapes, block_offsets(sizes), sum(sizes), Int(rank), sc, A0, B0)
end

nparams(a::PiSSA) = a.n
function reference_point(a::PiSSA{FT}) where {FT}
    θ0 = similar(first(a.A0), FT, a.n)
    foreach_array(a.A0, a.B0, a.offsets) do _, A0, B0, o
        copyto!(θ0, o + 1, A0, 1, length(A0))
        copyto!(θ0, o + length(A0) + 1, B0, 1, length(B0))
    end
    return θ0
end
segments(a::PiSSA) = reduce(
    vcat,
    [
        [:A => (o + 1):(o + a.rank * ni), :B => (o + a.rank * ni + 1):(o + a.rank * (ni + no))] for
        (o, (no, ni)) in zip(a.offsets, a.shapes)
    ],
)

function add_delta!(out::Collection{AbstractMatrix}, a::PiSSA, base::Collection{AbstractMatrix}, θ::AbstractVector, ::Nothing)
    check_inputs(a, out, base, θ)
    r, s = a.rank, a.scale
    foreach_array(out, a.A0, a.B0, a.offsets) do _, W, A0, B0, o
        no, ni = size(W)
        LinearAlgebra.mul!(W, param_block(θ, o + r * ni, no, r), param_block(θ, o, r, ni), s, true)
        LinearAlgebra.mul!(W, B0, A0, -s, true)
    end
    return out
end
