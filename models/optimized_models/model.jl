"""Metalhead ResNet-18 model for chest X-ray classification."""

using Flux
using Metalhead

function _try_load_pretrained!(model)
    try
        Metalhead.loadpretrain!(model, "resnet18-IMAGENET1K_V1")
        @info "Loaded ImageNet pretrained weights"
        return true
    catch err
        @warn "Could not load pretrained weights; training from scratch" exception=err
        return false
    end
end

function build_model(cfg)
    model = Metalhead.ResNet(18; pretrain=false, nclasses=cfg.num_classes)
    _try_load_pretrained!(model)
    backbone = model.layers[1]
    head = model.layers[2]
    return model, backbone, head
end

function predict(model, x)
    return softmax(model(x))
end

function predicted_classes(model, x)
    logits = model(x)
    return vec(argmax(logits; dims=1))
end
