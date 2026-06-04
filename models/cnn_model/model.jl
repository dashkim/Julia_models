"""ResNet-18 backbone + linear head for feature extraction."""

using Flux
using Metalhead

function build_resnet(cfg)
    model = Metalhead.ResNet(18; pretrain=false, nclasses=cfg.num_classes)
    try
        Metalhead.loadpretrain!(model, "resnet18-IMAGENET1K_V1")
    catch
        @warn "ImageNet pretrain unavailable; using random ResNet weights"
    end

    backbone = model.layers[1]
    head = model.layers[2]
    if head isa Dense
        return backbone, head
    end
    parts = collect(head)
    dense_idx = findlast(l -> l isa Dense, parts)
    classifier = parts[dense_idx]
    feature_extractor = dense_idx == 1 ? backbone : Chain(backbone, Chain(parts[1:(dense_idx - 1)]...)...)
    return feature_extractor, classifier
end
