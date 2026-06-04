"""Small CNN matching the proven PyTorch no_masks.py architecture."""

using Flux

function build_cnn(cfg)
    h, w = cfg.image_size
    feature_size = 128 * (h ÷ 8) * (w ÷ 8)

    return Chain(
        Conv((3, 3), 3 => 32, pad=SamePad()),
        relu,
        MaxPool((2, 2)),
        Conv((3, 3), 32 => 64, pad=SamePad()),
        relu,
        MaxPool((2, 2)),
        Conv((3, 3), 64 => 128, pad=SamePad()),
        relu,
        MaxPool((2, 2)),
        Flux.flatten,
        Dense(feature_size => 128),
        relu,
        Dense(128 => cfg.num_classes),
    )
end

function count_parameters(model)
    return sum(length, Flux.trainables(model))
end
