# Guide

## The contract

Every adapter is built from the arrays it will adapt, and then answers the same five questions.

| Function | Meaning |
|---|---|
| `nparams(adapter)` | the length of `θ` |
| `reference_point(adapter)` | the `θ₀` at which the adapter changes nothing |
| `segments(adapter)` | named pieces of `θ`, as `name => range`, covering `1:nparams(adapter)` in order |
| `add_delta!(out, adapter, base, θ)` | add the adapter's change at `θ` to the arrays in `out` |
| `apply!(out, adapter, base, θ)` | copy `base` into `out`, then `add_delta!` |

The adapter never sees your model. You collect the arrays you want to adapt into a vector, in whatever order you like, and pass that same vector (or one of identical shapes) every time:

```julia
base    = [W1, b1, W2]            # the arrays to adapt, frozen
adapted = map(similar, base)      # where the results go
```

Arrays are identified by their position in the vector, and their shapes are checked on every call: the wrong number of arrays, a wrong shape, or a `θ` of the wrong length throws a `DimensionMismatch`. Arrays and vectors must use one-based indexing.

## `apply!` versus `add_delta!`

`apply!` is the one to use for evaluating a model: it resets each output array to `base` and then adds the change, so calling it twice with the same `θ` gives the same result.

`add_delta!` only adds, so calling it twice adds the change twice. It is the primitive `apply!` is built from, for when you have already filled `out` yourself.

The output arrays must not alias the base arrays. `apply!` writes into `out`, and the base is what you are keeping frozen.

## Starting point and `reference_point`

Optimize `θ` starting from `reference_point(adapter)`. At that point `apply!` returns the base weights exactly, whatever the adapter, and that is the point of having it.

It is not always zero. For `LoRA`, `A` is initialized randomly and only `B` starts at zero. For `DoRA` the magnitude vector starts at the base weights' row norms. For `PiSSA` the factors start at the principal singular directions, and the adapter subtracts their product so that the net change is still zero. For `VeRA`, `d` starts at `d_init`. An optimizer that assumes it should start from `zeros(nparams)` will be wrong for these.

## Segments

`segments(adapter)` names the pieces of `θ`, such as `:A` and `:B` for each matrix of a `LoRA`, or `:m`, `:A`, `:B` for `DoRA`. The ranges cover `θ` in order. Use them when different parts of `θ` should be treated differently, for example to give each its own prior scale or learning rate:

```julia
for (name, range) in PEFT.segments(adapter)
    @show name, length(range)
end
```

`Full` takes a `names` keyword so you can label the pieces yourself. If you pass weights and biases alternately, `names = [:W, :b, :W, :b]` keeps their segments separate.

## `θ` layout

Within each array's block, `θ` stores matrices column-major (`vec`). Blocks appear in the order of the arrays you passed. Each adapter's page entry in [Adapters](adapters.md) gives its exact layout.

## Randomness

Adapters that use random factors draw them once, when you construct the adapter, from the `rng` you pass (`FourierFT` takes a `location_seed` instead). They are then frozen: the same adapter always gives the same change for the same `θ`. To get a different random draw, construct a new adapter.

## Two `Adapter` types

The low-rank adapters (`LoRA`, `LoRAFA`, `LoRAXS`, `PiSSA`, `DoRA`, `VeRA`, `TiedLoRA`, `TinyLoRA`) belong to the separate `LowRankAdaptation` package, and are subtypes of `LowRankAdaptation.Adapter`. The adapters in this package (`Full`, `BitFit`, `RandomSubspace`, `FourierFT`) are subtypes of `ParameterEfficientFineTuning.Adapter`. They are different abstract types, so `LoRA(...) isa PEFT.Adapter` is `false`.

This only matters if you dispatch on the abstract type. The functions in the table above work on both: the top-level `PEFT.nparams`, `PEFT.apply!` and the rest accept a low-rank adapter and pass it to `LowRankAdaptation`. So code written against `PEFT.apply!` works for every adapter.

## Sharing an adapter

An adapter holds only its frozen factors and shapes, and `apply!` writes only into the output arrays you give it. One adapter can therefore be shared between concurrent tasks as long as each task has its own output arrays.

## Things that depend on the base weights

`DoRA` computes its change from the base weights (it rescales the adapted weight row by row), and `PiSSA`, `LoRAXS` and `TinyLoRA` read the base weights' SVD when you construct them. So the `base` you pass to `apply!` should be the same weights you built the adapter from. `DoRA` also needs every row of every base matrix to have nonzero norm.
