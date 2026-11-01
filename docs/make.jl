using Documenter: Documenter
using ParameterEfficientFineTuning: ParameterEfficientFineTuning
using LowRankAdaptation: LowRankAdaptation   # @docs blocks use fully-qualified paths into both modules

Documenter.makedocs(
    sitename = "ParameterEfficientFineTuning.jl",
    format = Documenter.HTML(
        prettyurls = get(ENV, "CI", "false") == "true",
        canonical = "https://jbphyswx.github.io/ParameterEfficientFineTuning.jl",
    ),
    modules = [ParameterEfficientFineTuning, LowRankAdaptation],
    pages = [
        "Home" => "index.md",
        "Guide" => "guide.md",
        "Adapters" => "adapters.md",
        "API Reference" => "api.md",
    ],
    authors = "Jordan Benjamin",
    # The two modules each define `nparams`, `segments`, ..., and their docstrings link to them with
    # a bare `[`name`](@ref)`, which Documenter may not be able to resolve from outside either module.
    warnonly = [:cross_references],
)

Documenter.deploydocs(
    repo = "github.com/jbphyswx/ParameterEfficientFineTuning.jl",
    devbranch = "main",
)
