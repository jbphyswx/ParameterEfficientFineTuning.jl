"""
    LoRAXS(weights; rank, alpha, scaling)

`ΔW = s·U_r·R·Σ_r·V_rᵀ` with `U_r, Σ_r, V_r` the frozen rank-`r` truncated SVD of the base `W` and only
`R ∈ R^{r×r}` trainable (LoRA-XS, Bałazy et al. 2024, arXiv:2405.17604, in the order of the reference
implementation, `Σ_r` on the input side of `R`). The reference point is `R = 0`. `θ` per matrix: `vec(R)`,
column-major.
"""
struct LoRAXS{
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
    U::VM
    Q::VM
end

function LoRAXS(base::Collection{AbstractMatrix}; rank::Integer, alpha::Real, scaling::LoRAScaling)
    shapes = array_shapes(base)
    FT = float_type(base)
    factors = map(W -> truncated_svd(FT, W, rank), base)
    U = map(f -> f[1], factors)
    Q = map(f -> f[2] .* permutedims(f[3]), factors)
    sizes = map(_ -> rank^2, shapes)
    return LoRAXS(shapes, block_offsets(sizes), sum(sizes), Int(rank), lora_scale(scaling, FT(alpha), rank), U, Q)
end

nparams(a::LoRAXS) = a.n
reference_point(a::LoRAXS{FT}) where {FT} = zeros_like(first(a.U), FT, a.n)
segments(a::LoRAXS) = [:R => (o + 1):(o + a.rank^2) for o in a.offsets]

workspace(a::LoRAXS{FT}, θ::AbstractVector) where {FT} =
    (; M = similar(first(a.Q), promote_type(FT, eltype(θ)), a.rank, maximum(last, a.shapes)))

function add_delta!(out::Collection{AbstractMatrix}, a::LoRAXS, base::Collection{AbstractMatrix}, θ::AbstractVector, ws)
    check_inputs(a, out, base, θ)
    r, s = a.rank, a.scale
    foreach_array(out, a.U, a.Q, a.offsets) do _, W, U, Q, o
        M = view(ws.M, :, 1:size(W, 2))
        LinearAlgebra.mul!(M, param_block(θ, o, r, r), Q)
        LinearAlgebra.mul!(W, U, M, s, true)
    end
    return out
end
