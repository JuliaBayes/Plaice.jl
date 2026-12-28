# 0.1.9

Allow simplex transforms to be used with Reactant without requiring `@allowscalar`. (#47)

# 0.1.8

Compute simplex transforms (and the associated log-Jacobian) more accurately for very small components. (#45, #27)

# 0.1.7

Use centered stick breaking for joint order statistics with finite interval bounds, improving numerical stability. (#35)

Prevent the bijectors for univariate distributions on the unit interval (most notably `Beta`) from promoting samples to Float64. (#35)

# 0.1.6

`Plaice.test_reactant` (and anything that calls it, e.g. `Plaice.test_all`) now skip testing gradients for discrete distributions. (#38)

# 0.1.5

The `Truncate` and `Untruncate` bijectors now work even if their parameters are traced Reactant numbers. (#36, #37)

# 0.1.4

Declare and document `ProductVecTransform` and `Elementwise` as public API for downstream product bijector implementations.

Fix a bug with Enzyme on named product distribution bijectors.

# 0.1.3

Improve numerical stability of `Truncate` and `Untruncate`.

# 0.1.2

(Substantially) improve the performance of matrix and Cholesky bijectors.

# 0.1.1

Added a workaround for a Julia 1.13 bug which caused `test_allocations` to crash depending on the value of `expected_zero_allocs`.

# 0.1.0

Initial release.
