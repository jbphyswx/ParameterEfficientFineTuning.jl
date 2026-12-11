"""
A parameterization `θ ↦ Δ` of changes to an ordered collection of parameter arrays.

Adapters implement [`nparams`](@ref), [`reference_point`](@ref), [`segments`](@ref), [`workspace`](@ref), and
[`add_delta!`](@ref). An adapter may be shared by concurrent tasks with separate output arrays and workspaces.
The caller selects the arrays, as a tuple or an abstract vector; adapters have no knowledge of the model
containing them. Per-array data is stored in a collection of the same kind as the selection, and frozen arrays
are arrays of the same kind as the parameter arrays. Frozen arrays, scales, and `θ₀` take the floating-point type
of the arrays the adapter is built from.
"""
abstract type Adapter end

"""A tuple or an abstract vector with elements of type `T`."""
const Collection{T} = Union{Tuple{Vararg{T}}, AbstractVector{<:T}}

"""Number of trainable parameters of an adapter."""
function nparams end

"""`θ₀` at which the adapter changes nothing."""
function reference_point end

"""
    segments(adapter) -> Vector{Pair{Symbol, UnitRange{Int}}}

Named pieces of `θ`, covering `1:nparams(adapter)` in order.
"""
function segments end

"""
    workspace(adapter, θ)

Buffers [`add_delta!`](@ref) needs for parameters with the element type of `θ`, or `nothing`. Each concurrent task
needs its own workspace.
"""
workspace(::Adapter, ::AbstractVector) = nothing

"""
    add_delta!(out, adapter, base, θ, workspace)

Add the adapter's change to the ordered arrays in `out`, using the buffers from [`workspace`](@ref). `base` supplies
frozen parameters for adapters whose change depends on them. Both collections must match the construction shapes.
"""
function add_delta! end

"""
    apply!(out, adapter, base, θ, workspace)

Reset the selected arrays in `out` to `base`, then add the adapter's change at `θ`.
The output arrays must not alias the frozen base arrays.
"""
function apply!(out::Collection{AbstractArray}, a::Adapter, base::Collection{AbstractArray}, θ::AbstractVector, ws)
    check_inputs(a, out, base, θ)
    foreach_array((_, o, b) -> copyto!(o, b), out, base)
    add_delta!(out, a, base, θ, ws)
    return out
end

"""The `dims`-shaped block of `x` starting after offset `o`, as a view."""
param_block(x::AbstractVector, o::Integer, dims::Integer...) = reshape(view(x, (o + 1):(o + prod(dims))), dims...)

"""Copy of `x` in an array of the same kind as `proto`."""
array_like(proto::AbstractArray, x::AbstractArray) = copyto!(similar(proto, eltype(x), size(x)), x)

"""Array of zeros with element type `T` and size `dims`, of the same kind as `proto`."""
zeros_like(proto::AbstractArray, ::Type{T}, dims::Integer...) where {T} = fill!(similar(proto, T, dims...), zero(T))

"""
    foreach_array(f, collections...)

Call `f(k, c₁[k], c₂[k], …)` for each index `k` of the equal-length `collections`. For tuples one call per element
is generated with constant indices, so `f` is called with each element's concrete type; for other collections `f`
is called from a loop over `k`.
"""
@generated function foreach_array(f::F, cs::Vararg{Tuple, N}) where {F, N}
    calls = [:(f($k, $((:(cs[$c][$k]) for c in 1:N)...))) for k in 1:fieldcount(cs[1])]
    return Expr(:block, calls..., :nothing)
end
function foreach_array(f::F, cs::Vararg{Any, N}) where {F, N}
    for k in eachindex(first(cs))
        f(k, map(c -> c[k], cs)...)
    end
    return nothing
end

"""Indices of `base`, as a tuple for a tuple."""
array_indices(base::Tuple) = ntuple(identity, length(base))
array_indices(base::AbstractVector) = eachindex(base)

"""Shapes of the parameter arrays, after checking that the selection is non-empty and one-based."""
function array_shapes(base::Collection{AbstractArray})
    isempty(base) && throw(ArgumentError("parameter selection is empty"))
    Base.require_one_based_indexing(base)
    foreach_array((_, x) -> Base.require_one_based_indexing(x), base)
    return map(size, base)
end

"""Floating-point type of the parameter arrays, promoted across them."""
float_type(base::Collection{AbstractArray}) = float(mapreduce(eltype, promote_type, base))

"""Start offsets in `θ` of consecutive blocks with lengths `sizes`."""
block_offsets(sizes) = accumulate(+, sizes) .- sizes

function check_arrays(a::Adapter, arrays::Collection{AbstractArray})
    Base.require_one_based_indexing(arrays)
    length(arrays) == length(a.shapes) || throw(DimensionMismatch("parameter array counts differ"))
    foreach_array(arrays, a.shapes) do k, x, shape
        Base.require_one_based_indexing(x)
        size(x) == shape || throw(DimensionMismatch("parameter array $k has the wrong shape"))
    end
    return nothing
end

function check_inputs(a::Adapter, out, base, θ::AbstractVector)
    Base.require_one_based_indexing(θ)
    length(θ) == nparams(a) || throw(DimensionMismatch("adapter has $(nparams(a)) parameters, θ has $(length(θ))"))
    check_arrays(a, out)
    check_arrays(a, base)
    return nothing
end

"""Rank-`r` truncated SVD of `W` in `FT`, in arrays like `W`: `(U_r, σ_r, V_r)` with `W ≈ U_r * Diagonal(σ_r) * V_r'`."""
function truncated_svd(::Type{FT}, W::AbstractMatrix, r::Integer) where {FT <: AbstractFloat}
    1 <= r <= minimum(size(W)) || throw(ArgumentError("rank $r is outside 1:$(minimum(size(W))) for a $(size(W)) weight"))
    F = LinearAlgebra.svd(convert(AbstractMatrix{FT}, W))
    return array_like(W, F.U[:, 1:r]), array_like(W, F.S[1:r]), array_like(W, F.V[:, 1:r])
end
