"""Conjugate gradient for symmetric positive-definite linear systems A x = b."""

using LinearAlgebra

"""
    cg!(A, b; x0=zeros(length(b)), tol=1e-8, maxiter=length(b)*10)

Solve `A * x ≈ b` with conjugate gradient. `A` may be a matrix or callable `A(x)`.
Returns `(x, iterations, residual_norm)`.
"""
function cg!(A, b::AbstractVector; x0=nothing, tol=1e-8, maxiter=length(b) * 10)
    n = length(b)
    bnorm = max(norm(b), eps(Float64))
    tol_sq = (tol * bnorm)^2
    x = x0 === nothing ? zeros(eltype(b), n) : copy(x0)
    r = b - _apply_A(A, x)
    p = copy(r)
    rsold = dot(r, r)
    rsold < tol_sq && return x, 0, sqrt(rsold)

    for k in 1:maxiter
        Ap = _apply_A(A, p)
        α = rsold / dot(p, Ap)
        x .+= α .* p
        r .-= α .* Ap
        rsnew = dot(r, r)
        if rsnew < tol_sq
            return x, k, sqrt(rsnew)
        end
        p .= r .+ (rsnew / rsold) .* p
        rsold = rsnew
    end

    return x, maxiter, sqrt(rsold)
end

_apply_A(A::AbstractMatrix, x::AbstractVector) = A * x
_apply_A(A::Function, x::AbstractVector) = A(x)
