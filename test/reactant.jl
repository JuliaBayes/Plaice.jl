module PlaiceReactantTests

# The Reactant tests in `test_all` build the bijectors outside the compiled function, so
# their parameters (e.g. the bounds of `Truncate`) are not traced numbers.
#
# However, inside a probabilistic model, these parameters can depend on other parameters
# (e.g. `x ~ dist; Uniform(0, x)`), in which case they are traced numbers.
#
# This module tests that the bijectors can be compiled when their parameters are traced
# numbers.

using Pkg
Pkg.add("Reactant")

using Plaice
using Plaice: Truncate, Untruncate, Exp, Log, SimplexBijector
using Reactant: Reactant, @jit
using Enzyme: Enzyme
using ForwardDiff: ForwardDiff
using Test

# Stricter version of `isapprox(xs, ys)`, which compares each pair of elements separately,
# in addition to the usual norm. This ensures that errors in small elements aren't masked.
elementwise_isapprox(xs, ys) = xs ≈ ys && all(isapprox.(xs, ys))

"""
    test_traced_params(bijector_constructor, params, x)

Check that `bijector_constructor(params...)` gives a bijector that can be compiled when
`params` are traced numbers, and that its output, log-Jacobian, and their gradients with
respect to both the parameters and the input `x` match the non-compiled results.
"""
function test_traced_params(bijector_constructor, params, x)
    # Do NOT extract the call `bijector_constructor(params...)`! That would defeat the
    # whole purpose of the test.
    transform(ps, x) = bijector_constructor(ps...)(x)
    wladj(ps, x) = Plaice.with_logabsdet_jacobian(bijector_constructor(ps...), x)

    @testset "$(bijector_constructor(params...)) at $x" begin
        # Need `track_numbers=true` as plain numbers are not traced by default.
        ps_r = map(p -> Reactant.to_rarray(p; track_numbers=true), params)
        x_r = Reactant.to_rarray(x; track_numbers=true)

        @testset "transform" begin
            @test Float64(@jit transform(ps_r, x_r)) ≈ transform(params, x)
        end

        @testset "with_logabsdet_jacobian" begin
            expected_y, expected_ladj = wladj(params, x)
            y, ladj = @jit wladj(ps_r, x_r)
            @test Float64(y) ≈ expected_y
            @test Float64(ladj) ≈ expected_ladj
        end

        @testset "gradient of transform" begin
            # Use sum to collapse to a scalar.
            g(args...) = sum(transform(Base.front(args), last(args)))
            ref_grad = ForwardDiff.gradient(v -> g(v...), [params..., x])
            result = @jit Enzyme.gradient(Enzyme.Reverse, g, ps_r..., x_r)
            @test collect(map(Float64, result)) ≈ ref_grad
        end

        @testset "gradient of ladj wrt params and input" begin
            g(args...) = last(wladj(Base.front(args), last(args)))
            ref_grad = ForwardDiff.gradient(v -> g(v...), [params..., x])
            result = @jit Enzyme.gradient(Enzyme.Reverse, g, ps_r..., x_r)
            @test collect(map(Float64, result)) ≈ ref_grad
        end
    end
end

@testset "Reactant: bijectors with traced parameters" begin
    for (lower, upper) in ((0.0, 1.0), (0.0, Inf), (-Inf, 1.0), (-Inf, Inf))
        y = 0.3
        test_traced_params(Truncate, (lower, upper), y)
        test_traced_params(Untruncate, (lower, upper), Truncate(lower, upper)(y))
    end
    for sign in (1, -1)
        y = 0.3
        test_traced_params(b -> Exp(b, sign), (1.0,), y)
        test_traced_params(b -> Log(b, sign), (1.0,), Exp(1.0, sign)(y))
    end
end

@testset "Reactant: SimplexBijector" begin
    Reactant.allowscalar(false)
    b = SimplexBijector()
    @testset "$name at $v" for x in (
            [0.2, 0.3, 0.5],
            [0.25, 0.75, eps()^2], # check that small components aren't lost
        ),
        (name, f, v) in (("forward", b, x), ("inverse", inverse(b), b(x)))

        v_r = Reactant.to_rarray(v)

        @testset "transform" begin
            @test elementwise_isapprox(Array(@jit f(v_r)), f(v))
        end

        @testset "with_logabsdet_jacobian" begin
            expected_y, expected_ladj = with_logabsdet_jacobian(f, v)
            y, ladj = @jit with_logabsdet_jacobian(f, v_r)
            @test elementwise_isapprox(Array(y), expected_y)
            @test Float64(ladj) ≈ expected_ladj
        end

        @testset "gradient" begin
            # Use sum(abs2, y) rather than sum(y), since the latter is constant on a simplex.
            function g(z)
                y, ladj = with_logabsdet_jacobian(f, z)
                return sum(abs2, y) + ladj
            end
            result = @jit Enzyme.gradient(Enzyme.Reverse, g, v_r)
            @test elementwise_isapprox(Array(only(result)), ForwardDiff.gradient(g, v))
        end
    end
end

end # module PlaiceReactantTests
