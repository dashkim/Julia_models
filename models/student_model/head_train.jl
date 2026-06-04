"""One epoch of MSE ridge gradient descent on the Flux head."""

using Flux
using Flux: gradient, onehotbatch, onecold
using Optimisers

include(joinpath(@__DIR__, "linear_head.jl"))

function _head_features(backbone, x, feat_mean, feat_std)
    feats = backbone(to_device(x))
    μ = to_device(reshape(feat_mean, :, 1))
    σ = to_device(reshape(feat_std, :, 1))
    return (feats .- μ) ./ σ
end

function mse_ridge_batch_loss(classifier, features, y::Vector{Int}, num_classes::Int, lambda::Real)
    Y = onehotbatch(y, 1:num_classes)
    logits = classifier(features)
    n = length(y)
    return sum(abs2, logits .- Y) / n + lambda * (sum(abs2, classifier.weight) + sum(abs2, classifier.bias))
end

function train_head_mse_epoch!(backbone, classifier, train_loader, opt_state, num_classes, lambda, feat_mean, feat_std)
    loss_sum, correct, n = 0.0, 0, 0
    for (x, y) in train_loader
        features = _head_features(backbone, x, feat_mean, feat_std)
        gs = gradient(classifier) do c
            mse_ridge_batch_loss(c, features, y, num_classes, lambda)
        end
        Optimisers.update!(opt_state, classifier, gs[1])
        preds = vec(onecold(classifier(features)))
        bs = length(y)
        loss_sum += mse_ridge_batch_loss(classifier, features, y, num_classes, lambda) * bs
        correct += count(==(true), preds .== y)
        n += bs
    end
    return loss_sum / n, correct / n
end

function evaluate_mse_head(backbone, classifier, loader, num_classes::Int, lambda::Real, feat_mean, feat_std)
    loss_sum, correct, n_samples = 0.0, 0, 0
    confusion = zeros(Int, num_classes, num_classes)
    for (x, y) in loader
        features = _head_features(backbone, x, feat_mean, feat_std)
        bs = length(y)
        loss_sum += mse_ridge_batch_loss(classifier, features, y, num_classes, lambda) * bs
        preds = vec(onecold(classifier(features)))
        for (pred, target) in zip(preds, y)
            confusion[target, pred] += 1
            pred == target && (correct += 1)
        end
        n_samples += bs
    end
    return (loss=loss_sum / n_samples, accuracy=correct / n_samples, macro_f1=macro_f1(confusion), confusion=confusion)
end

function load_classifier_from_weights!(classifier::Dense, W, b)
    classifier.weight .= to_device(W)
    classifier.bias .= to_device(b)
end

function head_weight_relative_error(classifier::Dense, direct_head::CGLinearHead)
    W = Matrix{Float32}(to_cpu(classifier.weight))
    b = Vector{Float32}(to_cpu(classifier.bias))
    return weight_relative_error(hcat(W, reshape(b, :, 1)), hcat(direct_head.W, reshape(direct_head.b, :, 1)))
end
