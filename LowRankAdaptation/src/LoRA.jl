"""Scale `s` in `ΔW = s·B·A`."""
abstract type LoRAScaling end

"""`s = α/r` (Hu et al. 2021, arXiv:2106.09685 §4.1)."""
struct StandardScaling <: LoRAScaling end

"""`s = α/√r` (rsLoRA, Kalajdzievski 2023, arXiv:2312.03732)."""
struct RankStabilizedScaling <: LoRAScaling end

lora_scale(::StandardScaling, α::Real, r::Integer) = α / r
lora_scale(::RankStabilizedScaling, α::Real, r::Integer) = α / sqrt(oftype(α, r))

"""Distribution of a frozen or initial random factor with `fan_in` columns."""
abstract type FactorInit end

"""
    KaimingUniformInit(a)

torch `kaiming_uniform_(·, a)` in `fan_in` mode: `U(-bound, bound)` with `bound = √3·√(2/(1+a²))/√fan_in`
(torch/nn/init.py). `a = √5` is the loralib and PEFT initialization of LoRA's `A` (`bound = 1/√fan_in`);
`a = 0` is PEFT's VeRA `_kaiming_init` (`bound = √(6/fan_in)`).
"""
struct KaimingUniformInit{T <: Real} <: FactorInit
    a::T
end

kaiming_bound(::Type{FT}, init::KaimingUniformInit, fan_in::Integer) where {FT <: AbstractFloat} =
    sqrt(FT(3)) * sqrt(2 / (1 + FT(init.a)^2)) / sqrt(FT(fan_in))

"""`N(0, std²)` entries."""
struct GaussianInit{T <: Real} <: FactorInit
    std::T
end

draw_factor(rng::Random.AbstractRNG, ::Type{FT}, init::KaimingUniformInit, rows::Integer, fan_in::Integer) where {FT <: AbstractFloat} =
    kaiming_bound(FT, init, fan_in) .* (2 .* Random.rand(rng, FT, rows, fan_in) .- 1)
draw_factor(rng::Random.AbstractRNG, ::Type{FT}, init::GaussianInit, rows::Integer, fan_in::Integer) where {FT <: AbstractFloat} =
    FT(init.std) .* Random.randn(rng, FT, rows, fan_in)

"""
    LoRA(weights; rank, alpha, scaling, init, rng)

`ΔW = s·B·A` with `A ∈ R^{r×n_in}`, `B ∈ R^{n_out×r}` both trainable (Hu et al. 2021). The reference point is
`A = A₀` drawn from `init`, `B = 0`. `θ` per matrix: `vec(A)` then `vec(B)`, column-major.
"""
struct LoRA{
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
end

function LoRA(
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
    sizes = map(((no, ni),) -> rank * (no + ni), shapes)
    A0 = map(W -> array_like(W, draw_factor(rng, FT, init, rank, size(W, 2))), base)
    return LoRA(shapes, block_offsets(sizes), sum(sizes), Int(rank), lora_scale(scaling, FT(alpha), rank), A0)
end

nparams(a::LoRA) = a.n
function reference_point(a::LoRA{FT}) where {FT}
    θ0 = zeros_like(first(a.A0), FT, a.n)
    foreach_array((_, A0, o) -> copyto!(θ0, o + 1, A0, 1, length(A0)), a.A0, a.offsets)
    return θ0
end
segments(a::LoRA) = reduce(
    vcat,
    [
        [:A => (o + 1):(o + a.rank * ni), :B => (o + a.rank * ni + 1):(o + a.rank * (ni + no))] for
        (o, (no, ni)) in zip(a.offsets, a.shapes)
    ],
)

function add_delta!(out::Collection{AbstractMatrix}, a::LoRA, base::Collection{AbstractMatrix}, θ::AbstractVector, ::Nothing)
    check_inputs(a, out, base, θ)
    r, s = a.rank, a.scale
    foreach_array(out, a.offsets) do _, W, o
        no, ni = size(W)
        LinearAlgebra.mul!(W, param_block(θ, o + r * ni, no, r), param_block(θ, o, r, ni), s, true)
    end
    return out
end

"""
    LoRAFA(weights; rank, alpha, scaling, init, rng)

`ΔW = s·B·A₀` with `A₀` frozen (drawn from `init`) and only `B ∈ R^{n_out×r}` trainable (LoRA-FA, Zhang et al.
2023, arXiv:2308.03303). The reference point is `B = 0`. `θ` per matrix: `vec(B)`, column-major.
"""
struct LoRAFA{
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
end

function LoRAFA(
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
    sizes = map(((no, _),) -> rank * no, shapes)
    A0 = map(W -> array_like(W, draw_factor(rng, FT, init, rank, size(W, 2))), base)
    return LoRAFA(shapes, block_offsets(sizes), sum(sizes), Int(rank), lora_scale(scaling, FT(alpha), rank), A0)
end

nparams(a::LoRAFA) = a.n
reference_point(a::LoRAFA{FT}) where {FT} = zeros_like(first(a.A0), FT, a.n)
segments(a::LoRAFA) = [:B => (o + 1):(o + a.rank * no) for (o, (no, _)) in zip(a.offsets, a.shapes)]

function add_delta!(out::Collection{AbstractMatrix}, a::LoRAFA, base::Collection{AbstractMatrix}, θ::AbstractVector, ::Nothing)
    check_inputs(a, out, base, θ)
    r, s = a.rank, a.scale
    foreach_array(out, a.A0, a.offsets) do _, W, A0, o
        LinearAlgebra.mul!(W, param_block(θ, o, size(W, 1), r), A0, s, true)
    end
    return out
end
