# ParameterEfficientFineTuning.jl

Parameter-efficient fine-tuning as plain array maps. Pick some arrays out of a model, hand them to an *adapter*, and optimize a short vector `θ` instead of the weights themselves.

An adapter turns `θ` into additive changes for the arrays you chose. It knows nothing about the model that holds those arrays, and it doesn't care how you optimize `θ`. You decide which arrays to adapt. The adapter tells you how many parameters it has, where its "change nothing" point is, and how `θ` is laid out.

## Quick start

```julia
using ParameterEfficientFineTuning: ParameterEfficientFineTuning as PEFT
using Random: Random

rng  = Random.Xoshiro(1)
base = [randn(rng, 64, 32), randn(rng, 10, 64)]     # the frozen weights

LRA = PEFT.LowRankAdaptation
adapter = LRA.LoRA(base; rank = 4, alpha = 8,
                   scaling = LRA.StandardScaling(),
                   init = LRA.KaimingUniformInit(sqrt(5)), rng)

PEFT.nparams(adapter)                  # 680 trainable parameters, against 2688 weights
θ = PEFT.reference_point(adapter)      # the θ at which the adapter changes nothing

adapted = map(similar, base)           # buffers you own
PEFT.apply!(adapted, adapter, base, θ) # adapted == base at the reference point
```

## Where to go next

- [Guide](guide.md): the adapter contract, and the things that are easy to get wrong
- [Adapters](adapters.md): the parameterization, `θ` layout and reference point of each adapter
- [API Reference](api.md)
