# API Reference

The interface is marked `public` and not exported, so names are used qualified:

```julia
using ParameterEfficientFineTuning: ParameterEfficientFineTuning as PEFT
LRA = PEFT.LowRankAdaptation
```

The low-rank adapters belong to the `LowRankAdaptation` package. The functions in the interface (`nparams`, `reference_point`, `segments`, `add_delta!`, `apply!`) exist in both packages, and the `PEFT` versions accept adapters from either. See [Two `Adapter` types](guide.md#Two-Adapter-types).

## Interface

```@docs
ParameterEfficientFineTuning.Adapter
ParameterEfficientFineTuning.nparams
ParameterEfficientFineTuning.reference_point
ParameterEfficientFineTuning.segments
ParameterEfficientFineTuning.add_delta!
ParameterEfficientFineTuning.apply!
```

## Adapters in ParameterEfficientFineTuning

```@docs
ParameterEfficientFineTuning.Full
ParameterEfficientFineTuning.BitFit
ParameterEfficientFineTuning.RandomSubspace
ParameterEfficientFineTuning.projection
ParameterEfficientFineTuning.FourierFT
ParameterEfficientFineTuning.locations
```

## LowRankAdaptation

### Adapters

```@docs
LowRankAdaptation.LoRA
LowRankAdaptation.LoRAFA
LowRankAdaptation.LoRAXS
LowRankAdaptation.PiSSA
LowRankAdaptation.DoRA
LowRankAdaptation.VeRA
LowRankAdaptation.TiedLoRA
LowRankAdaptation.TiedLoRAComponents
LowRankAdaptation.TinyLoRA
```

### Scaling

```@docs
LowRankAdaptation.LoRAScaling
LowRankAdaptation.StandardScaling
LowRankAdaptation.RankStabilizedScaling
```

### Initialization

```@docs
LowRankAdaptation.FactorInit
LowRankAdaptation.KaimingUniformInit
LowRankAdaptation.GaussianInit
```

### Interface

The same five functions, for the standalone package.

```@docs
LowRankAdaptation.Adapter
LowRankAdaptation.nparams
LowRankAdaptation.reference_point
LowRankAdaptation.segments
LowRankAdaptation.add_delta!
LowRankAdaptation.apply!
```
