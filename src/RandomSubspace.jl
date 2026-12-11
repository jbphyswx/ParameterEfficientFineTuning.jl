"""
    RandomSubspace(arrays; dim, rng)

`Δ = P·θ` over the concatenated, column-major entries of the supplied arrays, with
`P ∈ R^{D×dim}` a frozen Gaussian matrix whose columns are normalized to unit length
(Li et al. 2018, arXiv:1804.08838, Eq. 2). The reference point is `θ = 0`.
"""
struct RandomSubspace{FT <: AbstractFloat, M <: AbstractMatrix{FT}, VS <: Collection{Tuple}, VO <: Collection{Integer}} <: Adapter
    shapes::VS
    offsets::VO
    D::Int
    P::M
end

function RandomSubspace(base::Collection{AbstractArray}; dim::Integer, rng::Random.AbstractRNG)
    dim >= 1 || throw(ArgumentError("dim must be ≥ 1"))
    shapes = array_shapes(base)
    sizes = map(length, base)
    D = sum(sizes)
    P = Random.randn(rng, float_type(base), D, dim)
    for j in 1:dim
        P[:, j] ./= sqrt(sum(abs2, view(P, :, j)))
    end
    return RandomSubspace(shapes, block_offsets(sizes), D, array_like(first(base), P))
end

nparams(a::RandomSubspace) = size(a.P, 2)
reference_point(a::RandomSubspace{FT}) where {FT} = zeros_like(a.P, FT, nparams(a))
segments(a::RandomSubspace) = [:coefficients => 1:nparams(a)]

"""The `D × dim` projection `P`."""
projection(a::RandomSubspace) = copy(a.P)

function add_delta!(out::Collection{AbstractArray}, a::RandomSubspace, base::Collection{AbstractArray}, θ::AbstractVector, ::Nothing)
    check_inputs(a, out, base, θ)
    foreach_array(out, a.offsets) do _, array, o
        LinearAlgebra.mul!(flat_view(array), view(a.P, (o + 1):(o + length(array)), :), θ, true, true)
    end
    return out
end
