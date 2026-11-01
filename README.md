# ParameterEfficientFineTuning.jl

Parameter-efficient fine-tuning as plain array maps. Pick some arrays out of a model, hand them to an *adapter*, and optimize a short vector `θ` instead of the weights themselves.

An adapter turns `θ` into additive changes for the arrays you chose. It knows nothing about the model that holds those arrays, and it doesn't care how you optimize `θ`. You decide which arrays to adapt. The adapter tells you how many parameters it has, where its "change nothing" point is, and how `θ` is laid out.

## Quick start

```julia
using ParameterEfficientFineTuning: ParameterEfficientFineTuning as PEFT
using Random: Random

rng  = Random.Xoshiro(1)
base = [randn(rng, 64, 32), randn(rng, 10, 64)]     # the frozen weights

# The low-rank adapters live in the LowRankAdaptation module, reachable through PEFT
LRA = PEFT.LowRankAdaptation
adapter = LRA.LoRA(base; rank = 4, alpha = 8,
                   scaling = LRA.StandardScaling(),
                   init = LRA.KaimingUniformInit(sqrt(5)), rng)

PEFT.nparams(adapter)                  # 680 trainable parameters, against 2688 weights
θ = PEFT.reference_point(adapter)      # the θ at which the adapter changes nothing

adapted = map(similar, base)           # buffers you own
PEFT.apply!(adapted, adapter, base, θ) # adapted == base at the reference point
```

To train, wrap `apply!` in your objective and optimize `θ`, starting from `reference_point`:

```julia
function loss(θ)
    PEFT.apply!(adapted, adapter, base, θ)
    return my_model_loss(adapted)      # your code: run the model with the adapted arrays
end
```

## Adapters

Sizes are per `n_out × n_in` weight with rank `r`.

| Adapter | What is trained | Parameters |
|---|---|---|
| `Full` | every entry of every array | `n_out·n_in` |
| `BitFit` | bias arrays only | length of each bias |
| `RandomSubspace` | coefficients in a frozen random subspace of all entries | `dim` in total |
| `FourierFT` | coefficients at random spectral locations | `n_frequency` |
| `LoRA` | low-rank factors `A` and `B` | `r(n_out + n_in)` |
| `LoRAFA` | `B` only, `A` frozen | `r·n_out` |
| `LoRAXS` | an `r × r` matrix inside the frozen SVD basis | `r²` |
| `PiSSA` | `A` and `B`, initialized from the principal singular directions | `r(n_out + n_in)` |
| `DoRA` | magnitude vector plus low-rank factors | `n_out + r(n_out + n_in)` |
| `VeRA` | two scaling vectors around frozen shared random factors | `n_out + r` |
| `TiedLoRA` | shared factors plus per-matrix scaling vectors, you choose which | depends on the configuration |
| `TinyLoRA` | one short vector shared by a group of matrices | `u` per group |

`Full`, `BitFit`, `RandomSubspace` and `FourierFT` are in this package. The low-rank family is the separate `LowRankAdaptation` package in the `LowRankAdaptation/` subdirectory, which can be used on its own. The papers and the exact parameterization of each are in [the adapters page](docs/src/adapters.md).

## Documentation

- [Guide](docs/src/guide.md): the adapter contract, and the things that are easy to get wrong
- [Adapters](docs/src/adapters.md): the parameterization, `θ` layout and reference point of each adapter
- [API reference](docs/src/api.md)
