"""
    Full(arrays; names = map(_ -> :W, arrays))

Free additive changes to every supplied parameter array. `θ` concatenates their entries in
column-major order. `names` labels the segments; for weights and biases supplied alternately,
use `[:W, :b, …]` to retain separate weight and bias prior scales.
"""
struct Full{FT <: AbstractFloat, VS <: Collection{Tuple}, VO <: Collection{Integer}, VN <: Collection{Symbol}} <: Adapter
    shapes::VS
    offsets::VO
    n::Int
    names::VN
end

function Full(base::Collection{AbstractArray}; names::Collection{Symbol} = map(_ -> :W, base))
    shapes = array_shapes(base)
    length(names) == length(base) || throw(DimensionMismatch("one segment name is needed per parameter array"))
    sizes = map(length, base)
    offsets = block_offsets(sizes)
    return Full{float_type(base), typeof(shapes), typeof(offsets), typeof(names)}(shapes, offsets, sum(sizes), names)
end

nparams(a::Full) = a.n
reference_point(a::Full{FT}) where {FT} = zeros(FT, a.n)
segments(a::Full) = [name => ((o + 1):(o + prod(shape))) for (name, o, shape) in zip(a.names, a.offsets, a.shapes)]

function add_delta!(out::Collection{AbstractArray}, a::Full, base::Collection{AbstractArray}, θ::AbstractVector, ::Nothing)
    check_inputs(a, out, base, θ)
    foreach_array((_, array, o) -> array .+= param_block(θ, o, size(array)...), out, a.offsets)
    return out
end

"""
    BitFit(biases)

Additive bias updates (Ben Zaken et al. 2022, arXiv:2106.10199). The caller supplies only
bias arrays. `θ` concatenates their entries in column-major order.
"""
struct BitFit{FT <: AbstractFloat, VS <: Collection{Tuple}, VO <: Collection{Integer}} <: Adapter
    shapes::VS
    offsets::VO
    n::Int
end

function BitFit(base::Collection{AbstractArray})
    shapes = array_shapes(base)
    sizes = map(length, base)
    offsets = block_offsets(sizes)
    return BitFit{float_type(base), typeof(shapes), typeof(offsets)}(shapes, offsets, sum(sizes))
end

nparams(a::BitFit) = a.n
reference_point(a::BitFit{FT}) where {FT} = zeros(FT, a.n)
segments(a::BitFit) = [:b => ((o + 1):(o + prod(shape))) for (o, shape) in zip(a.offsets, a.shapes)]

function add_delta!(out::Collection{AbstractArray}, a::BitFit, base::Collection{AbstractArray}, θ::AbstractVector, ::Nothing)
    check_inputs(a, out, base, θ)
    foreach_array((_, bias, o) -> bias .+= param_block(θ, o, size(bias)...), out, a.offsets)
    return out
end
