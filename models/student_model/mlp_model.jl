"""Frozen MLP backbone + linear classifier."""

using Flux
using Random

function build_mlp(cfg; rng=MersenneTwister(cfg.seed))
    backbone = Chain(
        Dense(cfg.num_features => cfg.hidden1), relu,
        Dense(cfg.hidden1 => cfg.hidden2), relu,
    )
    classifier = Dense(cfg.hidden2 => cfg.num_classes)
    for layer in (backbone.layers..., classifier)
        layer isa Dense || continue
        scale = sqrt(2.0f0 / size(layer.weight, 2))
        layer.weight .= scale .* randn(rng, Float32, size(layer.weight))
        fill!(layer.bias, 0.0f0)
    end
    return backbone, classifier
end
