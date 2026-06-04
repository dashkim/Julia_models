"""Extract frozen ResNet features into dense matrices (cached on disk)."""

using BSON
using BSON: @save, @load
using Flux
using Flux: onehotbatch

function extract_features(backbone, loader, num_classes::Int)
    Phi_cols = Vector{Vector{Float32}}()
    labels = Int[]
    for (x, y) in loader
        feats = backbone(x)
        feats isa AbstractArray{<:Any, 4} && (feats = Flux.flatten(feats))
        for j in 1:size(feats, 2)
            push!(Phi_cols, vec(feats[:, j]))
            push!(labels, y[j])
        end
    end
    F = length(Phi_cols[1])
    Phi = Matrix{Float32}(undef, F, length(labels))
    for (i, col) in enumerate(Phi_cols)
        Phi[:, i] .= col
    end
    return Phi, Matrix{Float32}(onehotbatch(labels, 1:num_classes)), labels
end

function load_or_extract_features!(backbone, train_loader, cfg)
    if isfile(cfg.feature_cache_path)
        data = BSON.load(cfg.feature_cache_path)
        return Matrix{Float32}(data[:Phi_matrix]), Matrix{Float32}(data[:Y]), Vector{Int}(data[:labels])
    end
    Phi, Y, labels = extract_features(backbone, train_loader, cfg.num_classes)
    mkpath(dirname(cfg.feature_cache_path))
    @save cfg.feature_cache_path Phi_matrix=Phi Y labels
    return Phi, Y, labels
end
