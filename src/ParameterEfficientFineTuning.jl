module ParameterEfficientFineTuning

using LinearAlgebra: LinearAlgebra
using LowRankAdaptation: LowRankAdaptation, LowRankAdaptation as LoRA
using Random: Random

public LowRankAdaptation, LoRA
public Adapter, nparams, reference_point, segments, workspace, add_delta!, apply!
public Full, BitFit, RandomSubspace, projection, FourierFT, locations

include("Adapters.jl")

# Keep the standalone low-rank package independent while exposing the umbrella interface.
nparams(a::LoRA.Adapter) = LoRA.nparams(a)
reference_point(a::LoRA.Adapter) = LoRA.reference_point(a)
segments(a::LoRA.Adapter) = LoRA.segments(a)
workspace(a::LoRA.Adapter, θ::AbstractVector) = LoRA.workspace(a, θ)
check_arrays(a::LoRA.Adapter, arrays::Collection{AbstractArray}) = LoRA.check_arrays(a, arrays)

apply!(out::Collection{AbstractArray}, a::LoRA.Adapter, base::Collection{AbstractArray}, θ::AbstractVector, ws) =
    LoRA.apply!(out, a, base, θ, ws)
add_delta!(out::Collection{AbstractArray}, a::LoRA.Adapter, base::Collection{AbstractArray}, θ::AbstractVector, ws) =
    LoRA.add_delta!(out, a, base, θ, ws)

include("Full.jl")
include("RandomSubspace.jl")
include("FourierFT.jl")

end
