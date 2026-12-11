"""
    TinyLoRA(weights, groups; rank, u, projection_init, rng)

`ΔW = U_r·Σ_r·(Σ_k v_k P_k)·V_rᵀ` (TinyLoRA, Morris et al. 2026, arXiv:2602.04118) with `U_r, Σ_r, V_r` the
frozen rank-`r` truncated SVD of the base `W`, fixed random `P_k ∈ R^{r×r}` (`k = 1:u`) per matrix drawn from
`projection_init`, and one trainable `v ∈ R^u` shared by every matrix of a group (the paper's weight tying). The
reference point is `v = 0`. `groups` partitions the indices of `weights`. `θ`: each group's `v`, in the order of `groups`.
"""
struct TinyLoRA{
    FT <: AbstractFloat,
    VN <: Collection{NTuple{2, Int}},
    VG <: Collection{Integer},
    VM <: Collection{AbstractMatrix{FT}},
    VP <: Collection{AbstractMatrix{FT}},
} <: Adapter
    shapes::VN
    group::VG
    ngroups::Int
    u::Int
    rank::Int
    US::VM
    Vt::VM
    P::VP
end

function TinyLoRA(
    base::Collection{AbstractMatrix},
    groups::AbstractVector{<:AbstractVector{<:Integer}};
    rank::Integer,
    u::Integer,
    projection_init::FactorInit,
    rng::Random.AbstractRNG,
)
    u >= 1 || throw(ArgumentError("u must be ≥ 1"))
    isempty(groups) && throw(ArgumentError("TinyLoRA needs at least one group"))
    any(isempty, groups) && throw(ArgumentError("TinyLoRA groups must be non-empty"))
    shapes = array_shapes(base)
    sites = reduce(vcat, groups)
    sort(sites) == eachindex(base) || throw(ArgumentError("TinyLoRA groups must partition the weight indices"))
    FT = float_type(base)
    group = map(i -> something(findfirst(g -> i in g, groups)), array_indices(base))
    factors = map(W -> truncated_svd(FT, W, rank), base)
    US = map(f -> f[1] .* permutedims(f[2]), factors)
    Vt = map(f -> permutedims(f[3]), factors)
    draws = [reduce(hcat, (vec(draw_factor(rng, FT, projection_init, rank, rank)) for _ in 1:u)) for _ in sites]
    P = map((W, i) -> array_like(W, draws[something(findfirst(==(i), sites))]), base, array_indices(base))
    return TinyLoRA(shapes, group, length(groups), Int(u), Int(rank), US, Vt, P)
end

nparams(a::TinyLoRA) = a.u * a.ngroups
reference_point(a::TinyLoRA{FT}) where {FT} = zeros_like(first(a.US), FT, nparams(a))
segments(a::TinyLoRA) = [:v => ((g - 1) * a.u + 1):(g * a.u) for g in 1:a.ngroups]

function workspace(a::TinyLoRA{FT}, θ::AbstractVector) where {FT}
    T = promote_type(FT, eltype(θ))
    return (; R = similar(first(a.Vt), T, a.rank^2), M = similar(first(a.Vt), T, a.rank, maximum(last, a.shapes)))
end

function add_delta!(out::Collection{AbstractMatrix}, a::TinyLoRA, base::Collection{AbstractMatrix}, θ::AbstractVector, ws)
    check_inputs(a, out, base, θ)
    r, u = a.rank, a.u
    foreach_array(out, a.US, a.Vt, a.P, a.group) do _, W, US, Vt, P, g
        LinearAlgebra.mul!(ws.R, P, view(θ, ((g - 1) * u + 1):(g * u)))
        M = view(ws.M, :, 1:size(W, 2))
        LinearAlgebra.mul!(M, param_block(ws.R, 0, r, r), Vt)
        LinearAlgebra.mul!(W, US, M, true, true)
    end
    return out
end
