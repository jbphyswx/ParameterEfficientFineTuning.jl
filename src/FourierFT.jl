"""
    FourierFT(weights; n_frequency, alpha, location_seed)

`ΔW = α·Re(ifft2(F))` (FourierFT, Gao et al. 2024, arXiv:2405.03003, as in PEFT's `get_delta_weight`), where the
`(n_out, n_in)` spectrum `F` is zero except at `n_frequency` locations holding the trainable coefficients `c`.
Locations are the first `n_frequency` entries of a random permutation of `0:(n_out·n_in − 1)` seeded with
`location_seed` for every matrix, read row-major (`row = idx ÷ n_in`, `col = idx % n_in`), so same-shaped matrices
share locations. With the `ifft2` normalization, `ΔW[p,q] = α/(n_out·n_in)·Σ_m c_m·cos(2π(p·j_m/n_out + q·k_m/n_in))`
for 0-based `p, q, j_m, k_m`, evaluated as `α/(n_out·n_in)·(C_p·diag(c)·C_qᵀ − S_p·diag(c)·S_qᵀ)` with frozen
`C_p[p,m] = cos(2π·p·j_m/n_out)`, `S_p[p,m] = sin(2π·p·j_m/n_out)` and `C_q`, `S_q` likewise over `q, k_m, n_in`.
The reference point is `c = 0`. `θ` per matrix: `c`.
"""
struct FourierFT{
    FT <: AbstractFloat,
    VN <: Collection{NTuple{2, Int}},
    VO <: Collection{Integer},
    VL <: Collection{AbstractMatrix{<:Integer}},
    VM <: Collection{AbstractMatrix{FT}},
} <: Adapter
    shapes::VN
    offsets::VO
    n::Int
    n_frequency::Int
    alpha::FT
    locations::VL
    Cp::VM
    Sp::VM
    Cq::VM
    Sq::VM
end

"""`(cos(2π·i·k/n), sin(2π·i·k/n))` for `i = 0:(n − 1)` and each `k` in `ks`, with the phase reduced mod 1 in `FT`."""
function fourier_basis(::Type{FT}, n::Integer, ks::AbstractVector{<:Integer}) where {FT}
    phase = [FT(mod(i * k, n)) / n for i in 0:(n - 1), k in ks]
    return cospi.(2 .* phase), sinpi.(2 .* phase)
end

function FourierFT(base::Collection{AbstractMatrix}; n_frequency::Integer, alpha::Real, location_seed::Integer)
    shapes = array_shapes(base)
    for (no, ni) in shapes
        1 <= n_frequency <= no * ni ||
            throw(ArgumentError("n_frequency $n_frequency is outside 1:$(no * ni) for a ($no, $ni) weight"))
    end
    FT = float_type(base)
    locations = map(shapes) do (no, ni)
        flat = Random.randperm(Random.MersenneTwister(location_seed), no * ni)[1:n_frequency] .- 1
        permutedims(hcat(flat .÷ ni, flat .% ni))
    end
    bases = map(base, locations) do W, L
        no, ni = size(W)
        (Cp, Sp), (Cq, Sq) = fourier_basis(FT, no, L[1, :]), fourier_basis(FT, ni, L[2, :])
        return array_like(W, Cp), array_like(W, Sp), array_like(W, Cq), array_like(W, Sq)
    end
    sizes = map(_ -> Int(n_frequency), shapes)
    return FourierFT(
        shapes,
        block_offsets(sizes),
        sum(sizes),
        Int(n_frequency),
        FT(alpha),
        locations,
        map(b -> b[1], bases),
        map(b -> b[2], bases),
        map(b -> b[3], bases),
        map(b -> b[4], bases),
    )
end

nparams(a::FourierFT) = a.n
reference_point(a::FourierFT{FT}) where {FT} = zeros_like(first(a.Cp), FT, a.n)
segments(a::FourierFT) = [:c => (o + 1):(o + a.n_frequency) for o in a.offsets]

"""The `2 × n_frequency` 0-based (row, column) spectrum locations of each site."""
locations(a::FourierFT) = a.locations

workspace(a::FourierFT{FT}, θ::AbstractVector) where {FT} =
    (; scaled = similar(first(a.Cq), promote_type(FT, eltype(θ)), maximum(last, a.shapes), a.n_frequency))

function add_delta!(out::Collection{AbstractMatrix}, a::FourierFT, base::Collection{AbstractMatrix}, θ::AbstractVector, ws)
    check_inputs(a, out, base, θ)
    nf = a.n_frequency
    foreach_array(out, a.Cp, a.Sp, a.Cq, a.Sq, a.offsets) do _, W, Cp, Sp, Cq, Sq, o
        no, ni = size(W)
        c = transpose(view(θ, (o + 1):(o + nf)))
        scaled = view(ws.scaled, 1:ni, :)
        norm = a.alpha / (no * ni)
        scaled .= Cq .* c
        LinearAlgebra.mul!(W, Cp, transpose(scaled), norm, true)
        scaled .= Sq .* c
        LinearAlgebra.mul!(W, Sp, transpose(scaled), -norm, true)
    end
    return out
end
