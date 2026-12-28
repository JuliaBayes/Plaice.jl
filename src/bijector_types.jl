# ---- Helpers ----

# Equivalent to `sum(f, x; init=zero_value)`, but the sum-with-init-kwarg is slower under AD
# (and VERY much slower under Mooncake in particular). See
# https://github.com/JuliaBayes/Wren.jl/pull/326.
@inline _sum_or_zero(f, x, zero_value) = isempty(x) ? zero_value : sum(f, x)

# ---- is_monotonically_increasing / is_monotonically_decreasing ----

"""
    is_monotonically_increasing(f)

Returns `true` if `f` is monotonically increasing.
"""
is_monotonically_increasing(f) = false
is_monotonically_increasing(::typeof(identity)) = true

"""
    is_monotonically_decreasing(f)

Returns `true` if `f` is monotonically decreasing.
"""
is_monotonically_decreasing(f) = false
is_monotonically_decreasing(::typeof(identity)) = false

# ---- SimplexBijector ----

####################
# Simplex bijector #
####################
struct SimplexBijector <: AbstractBijector end

(b::SimplexBijector)(x) = _simplex_bijector(x, b)
inverse(::SimplexBijector) = InverseSimplexBijector()

function with_logabsdet_jacobian(b::SimplexBijector, x)
    return _simplex_bijector(x, b), -_sum_or_zero(log, x, zero(eltype(x)))
end

struct InverseSimplexBijector <: AbstractBijector end
inverse(::InverseSimplexBijector) = SimplexBijector()

(::InverseSimplexBijector)(y) = first(_simplex_inv_bijector(y, false))
with_logabsdet_jacobian(::InverseSimplexBijector, y) = _simplex_inv_bijector(y, true)

function _simplex_bijector(x::AbstractArray, b::SimplexBijector)
    sz = size(x)
    K = size(x, 1)
    y = similar(x, Base.setindex(sz, K - 1, 1))
    _simplex_bijector!(y, x, b)
    return y
end

# Keep branches out of recorded AD tapes.
_simplex_logratio(x, remaining) = log(x) - log(remaining)
function _simplex_logratio(x::AbstractFloat, remaining::AbstractFloat)
    return x <= remaining ? log(x / remaining) : -log(remaining / x)
end

# Vector implementation.
function _simplex_bijector!(y, x::AbstractVector, ::SimplexBijector)
    K = length(x)
    @assert K > 1 "x needs to be of length greater than 1"
    T = eltype(x)
    remaining = x[K]
    # Sum the remaining mass directly to avoid cancellation near the simplex boundary.
    for k in (K-1):-1:1
        y[k] = _simplex_logratio(x[k], remaining) + log(T(K - k))
        remaining += x[k]
    end
    return y
end

# Matrix implementation.
function _simplex_bijector!(Y, X::AbstractMatrix, ::SimplexBijector)
    K, N = size(X, 1), size(X, 2)
    @assert K > 1 "x needs to be of length greater than 1"
    T = eltype(X)
    for n in 1:size(X, 2)
        remaining = X[K, n]
        for k in (K-1):-1:1
            Y[k, n] = _simplex_logratio(X[k, n], remaining) + log(T(K - k))
            remaining += X[k, n]
        end
    end

    return Y
end

# Each centered logit contributes log(p) + n * log(q), where n entries share
# the remaining mass. Taking logs of the rounded simplex can lose the tail.
function _simplex_step(t, n, calc_logjac)
    a = exp(-max(t, zero(t)))
    b = exp(min(t, zero(t)))
    denom = a + b
    lj = calc_logjac ? -log1pexp(-t) - n * log1pexp(t) : zero(t)
    return b / denom, a / denom, lj
end

# Reuse one exponential for both probabilities and the log-Jacobian.
function _simplex_step(t::AbstractFloat, n, calc_logjac)
    positive = t >= zero(t)
    e = exp(positive ? -t : t)
    large = inv(one(t) + e)
    small = e * large
    lj = calc_logjac ? (positive ? -n * t : t) - (n + 1) * log1p(e) : zero(t)
    return positive ? (large, small, lj) : (small, large, lj)
end

@inline function _simplex_inv_bijector(y::AbstractVecOrMat{T}, calc_logjac::Bool) where {T}
    K = size(y, 1) + 1
    @assert K > 1 "x needs to be of length greater than 1"
    x = similar(y, Base.setindex(size(y), K, 1))
    lj = zero(T)
    for j in axes(y, 2)
        remaining = one(T)
        for k in 1:(K-1)
            t = y[k, j] - log(T(K - k))
            p, q, logjac = _simplex_step(t, K - k, calc_logjac)
            x[k, j] = remaining * p
            remaining *= q
            lj += logjac
        end
        x[K, j] = remaining
    end
    return x, lj
end
