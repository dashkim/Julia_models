"""CG / direct linear head and evaluation."""

using Flux
using Flux: onehotbatch, onecold

include(joinpath(@__DIR__, "linear_head.jl"))

struct CGLinearHead
    W::Matrix{Float32}
    b::Vector{Float32}
    feat_mean::Vector{Float32}
    feat_std::Vector{Float32}
end

function build_cg_head(Phi_aug, Y, lambda, feat_mean, feat_std; kwargs...)
    W, iters, residual = solve_head_cg(Phi_aug, Y, lambda; kwargs...)
    W_mat, b_vec = split_weights(W)
    return CGLinearHead(W_mat, b_vec, feat_mean, feat_std), iters, residual
end

function build_direct_head(Phi_aug, Y, lambda, feat_mean, feat_std)
    W_mat, b_vec = split_weights(solve_head_direct(Phi_aug, Y, lambda))
    return CGLinearHead(W_mat, b_vec, feat_mean, feat_std)
end

function evaluate_cg_head(backbone, head::CGLinearHead, loader, num_classes::Int, lambda::Real)
    loss_sum, correct, n_samples = 0.0, 0, 0
    confusion = zeros(Int, num_classes, num_classes)
    for (x, y) in loader
        feats = standardize_columns(to_cpu(backbone(to_device(x))), head.feat_mean, head.feat_std)
        logits = head.W * feats .+ reshape(head.b, num_classes, 1)
        preds = vec(onecold(logits, 1:num_classes))
        Y_batch = Matrix{Float32}(onehotbatch(y, 1:num_classes))
        B = length(y)
        loss_sum += (sum(abs2, logits .- Y_batch) / B + lambda * (sum(abs2, head.W) + sum(abs2, head.b))) * B
        for (pred, target) in zip(preds, y)
            confusion[target, pred] += 1
            pred == target && (correct += 1)
        end
        n_samples += B
    end
    return (loss=loss_sum / n_samples, accuracy=correct / n_samples, macro_f1=macro_f1(confusion), confusion=confusion)
end
