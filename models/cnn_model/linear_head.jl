"""Ridge normal equations, CG, and direct solve for the linear head."""

using LinearAlgebra
using Statistics

include(joinpath(@__DIR__, "conjugate_gradient.jl"))

function feature_stats(Phi::AbstractMatrix{<:Real})
    mu = vec(mean(Phi, dims=2))
    sigma = max.(vec(std(Phi, dims=2)), 1.0f-6)
    return Float32.(mu), Float32.(sigma)
end

function standardize_columns(feats::AbstractMatrix{<:Real}, mu::AbstractVector, sigma::AbstractVector)
    return (feats .- reshape(mu, :, 1)) ./ reshape(sigma, :, 1)
end

function prepare_training_design(Phi_raw::AbstractMatrix{<:Real}, Y::AbstractMatrix{<:Real}, cfg)
    mu, sigma = feature_stats(Phi_raw)
    Phi = standardize_columns(Phi_raw, mu, sigma)
    F, N = size(Phi)
    Phi_aug = vcat(Phi, ones(eltype(Phi), 1, N))
    gram = Phi_aug * Phi_aug'
    lambda_eff = Float32(cfg.ridge_lambda_scale * mean(diag(gram)))
    H = gram + lambda_eff * I
    return Phi_aug, mu, sigma, lambda_eff, cond(H)
end

function build_normal_equations(Phi::AbstractMatrix{<:Real}, Y::AbstractMatrix{<:Real}, lambda::Real)
    return Phi * Phi' + lambda * I, Phi * Y'
end

function solve_head_cg(Phi, Y, lambda; rel_tol=1e-6, maxiter=5_000)
    H, B = build_normal_equations(Phi, Y, lambda)
    C = size(Y, 1)
    Wt = zeros(Float64, size(H, 1), C)
    total_iters, max_residual = 0, 0.0
    for c in 1:C
        wt, iters, res = cg!(H, vec(B[:, c]); tol=rel_tol, maxiter=maxiter)
        Wt[:, c] .= wt
        total_iters += iters
        max_residual = max(max_residual, res)
    end
    return Matrix{Float32}(Wt'), total_iters, max_residual
end

function solve_head_direct(Phi, Y, lambda)
    H, B = build_normal_equations(Phi, Y, lambda)
    return Matrix{Float32}((H \ B)')
end

function split_weights(W::AbstractMatrix{<:Real})
    return W[:, 1:(size(W, 2) - 1)], vec(W[:, end])
end

weight_relative_error(W_a, W_b) = norm(W_a - W_b) / max(norm(W_b), 1.0f-12)
