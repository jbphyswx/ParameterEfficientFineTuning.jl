"""Which components of [`TiedLoRA`](@ref) are trainable."""
Base.@kwdef struct TiedLoRAComponents
    A::Bool
    B::Bool
    u::Bool
    v::Bool
end

"""
    TiedLoRA(weights; rank, alpha, scaling, trainable, init, rng)

`ΔW = s·Λ_v·B·Λ_u·A` (Tied-LoRA, Renduchintala et al. 2024, arXiv:2311.09578, Eq. 1) with `A ∈ R^{r×n_in}` and
`B ∈ R^{n_out×r}` shared by every matrix and per-site `u ∈ R^r`, `v ∈ R^{n_out}`. `trainable` selects the trained
components (the paper's TL₂–TL₆ and LoRA/VeRA configurations); the rest stay at their initial values.
Initialization follows the paper's Table 1: `A` drawn from `init`, `u = 1`; if `v` is trained, `v = 0` and `B`
is drawn from `init`; otherwise, if `B` is trained, `B = 0` and `v = 1`. A configuration that trains neither `B`
nor `v` (TL₁) has `ΔW ≠ 0` at initialization and is rejected. All matrices must have the same shape.
`θ`: `vec(A)` if trained, `vec(B)` if trained, then per matrix `u` if trained and `v` if trained.
"""
struct TiedLoRA{
    FT <: AbstractFloat,
    VN <: Collection{NTuple{2, Int}},
    VO <: Collection{Integer},
    M <: AbstractMatrix{FT},
    V <: AbstractVector{FT},
} <: Adapter
    shapes::VN
    site_offsets::VO
    n::Int
    rank::Int
    scale::FT
    trainable::TiedLoRAComponents
    A0::M
    B0::M
    u0::V
    v0::V
end

function TiedLoRA(
    base::Collection{AbstractMatrix};
    rank::Integer,
    alpha::Real,
    scaling::LoRAScaling,
    trainable::TiedLoRAComponents,
    init::FactorInit,
    rng::Random.AbstractRNG,
)
    rank >= 1 || throw(ArgumentError("rank must be ≥ 1"))
    (trainable.B || trainable.v) ||
        throw(ArgumentError("Tied-LoRA with neither B nor v trained (TL1) has ΔW ≠ 0 at initialization"))
    shapes = array_shapes(base)
    allequal(shapes) || throw(ArgumentError("Tied-LoRA sites must share one shape; got $(unique(shapes))"))
    no, ni = first(shapes)
    FT = float_type(base)
    W = first(base)
    A0 = array_like(W, draw_factor(rng, FT, init, rank, ni))
    B0 = trainable.v ? array_like(W, draw_factor(rng, FT, init, no, rank)) : zeros_like(W, FT, no, rank)
    u0 = fill!(similar(W, FT, rank), one(FT))
    v0 = trainable.v ? zeros_like(W, FT, no) : fill!(similar(W, FT, no), one(FT))
    shared = (trainable.A ? rank * ni : 0) + (trainable.B ? no * rank : 0)
    per_site = (trainable.u ? rank : 0) + (trainable.v ? no : 0)
    site_offsets = shared .+ block_offsets(map(_ -> per_site, shapes))
    n = shared + per_site * length(shapes)
    n >= 1 || throw(ArgumentError("Tied-LoRA with no trainable component"))
    return TiedLoRA(
        shapes,
        site_offsets,
        n,
        Int(rank),
        lora_scale(scaling, FT(alpha), rank),
        trainable,
        A0,
        B0,
        u0,
        v0,
    )
end

nparams(a::TiedLoRA) = a.n

function segments(a::TiedLoRA)
    t, r = a.trainable, a.rank
    no, ni = first(a.shapes)
    out = Pair{Symbol, UnitRange{Int}}[]
    o = 0
    t.A && (push!(out, :A => (o + 1):(o + r * ni)); o += r * ni)
    t.B && (push!(out, :B => (o + 1):(o + no * r)); o += no * r)
    for _ in a.shapes
        t.u && (push!(out, :u => (o + 1):(o + r)); o += r)
        t.v && (push!(out, :v => (o + 1):(o + no)); o += no)
    end
    return out
end

function reference_point(a::TiedLoRA{FT}) where {FT}
    t = a.trainable
    θ0 = similar(a.A0, FT, a.n)
    o = 0
    t.A && (copyto!(θ0, o + 1, a.A0, 1, length(a.A0)); o += length(a.A0))
    t.B && (copyto!(θ0, o + 1, a.B0, 1, length(a.B0)); o += length(a.B0))
    for _ in a.shapes
        t.u && (copyto!(θ0, o + 1, a.u0, 1, length(a.u0)); o += length(a.u0))
        t.v && (copyto!(θ0, o + 1, a.v0, 1, length(a.v0)); o += length(a.v0))
    end
    return θ0
end

function workspace(a::TiedLoRA{FT}, θ::AbstractVector) where {FT}
    T = promote_type(FT, eltype(θ))
    return (; Bv = similar(a.B0, T, size(a.B0)), Au = similar(a.A0, T, size(a.A0)))
end

function add_delta!(out::Collection{AbstractMatrix}, a::TiedLoRA, base::Collection{AbstractMatrix}, θ::AbstractVector, ws)
    check_inputs(a, out, base, θ)
    t, r = a.trainable, a.rank
    no, ni = first(a.shapes)
    oB = t.A ? r * ni : 0
    if t.A
        t.B ? tied_sites!(out, a, θ, ws, param_block(θ, 0, r, ni), param_block(θ, oB, no, r)) :
            tied_sites!(out, a, θ, ws, param_block(θ, 0, r, ni), a.B0)
    else
        t.B ? tied_sites!(out, a, θ, ws, a.A0, param_block(θ, oB, no, r)) : tied_sites!(out, a, θ, ws, a.A0, a.B0)
    end
    return out
end

"""Add `s·Λ_v·B·Λ_u·A` to every site, with each site's `u` and `v` from `θ` or frozen."""
function tied_sites!(out, a::TiedLoRA, θ::AbstractVector, ws, A::AbstractMatrix, B::AbstractMatrix)
    t, r, no = a.trainable, a.rank, size(B, 1)
    foreach_array(out, a.site_offsets) do _, W, o
        if t.u
            ws.Au .= view(θ, (o + 1):(o + r)) .* A
        else
            ws.Au .= a.u0 .* A
        end
        ov = o + (t.u ? r : 0)
        if t.v
            ws.Bv .= view(θ, (ov + 1):(ov + no)) .* B
        else
            ws.Bv .= a.v0 .* B
        end
        LinearAlgebra.mul!(W, ws.Bv, ws.Au, a.scale, true)
    end
    return out
end
