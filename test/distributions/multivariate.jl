module PlaiceMultivariateTests

using Distributions
using LinearAlgebra
using Test
using Plaice
using Enzyme: Enzyme
using ForwardDiff: ForwardDiff
using ReverseDiff: ReverseDiff
using Mooncake: Mooncake

multivariates = [
    # identity transforms (discrete multivariate)
    Multinomial(10, [0.2, 0.5, 0.3]),
    # identity transforms (continuous multivariate)
    MvNormal([0.0, 0.0], I),
    MvNormalCanon([1.0, 2.0, 3.0], [4.0 -2.0 -1.0; -2.0 5.0 -1.0; -1.0 -1.0 6.0]),
    MvTDist(5.0, zeros(2), Matrix(1.0I, 2, 2)),
    MvTDist(1.0, [1.0, -1.0, 0.5], [2.0 0.5 0.0; 0.5 3.0 0.5; 0.0 0.5 1.5]),
    # broadcast exp/log
    MvLogNormal([0.0, 0.0], I),
    # simplex distribution
    MvLogitNormal([1.0, 2.0], Diagonal([4.0, 5.0])),
    Dirichlet([2.0, 3.0, 5.0]),
]

@testset "Multivariates" begin
    @testset "Sparse simplex" begin
        for T in (Float32, Float64)
            x = T[0.5, prevfloat(T(0.5)), eps(T)/4, eps(T)^3]
            b = to_unconstrained_vec(Dirichlet(ones(T, 4)))
            # The prefix rounds to one, but the remaining mass is positive.
            for xs in (x, reshape(x, :, 1))
                y, logjac = with_logabsdet_jacobian(b, xs)
                xnew = inverse(b)(y)
                @test all(isfinite, y)
                @test all(isapprox.(xnew, xs))
                jac = ForwardDiff.jacobian(
                    t -> vec(inverse(b)(reshape(t, size(y))))[1:(end-1)],
                    vec(y),
                )
                @test logjac ≈ -first(logabsdet(jac))
            end
        end
    end

    @testset "Empty simplex batch" begin
        b = to_unconstrained_vec(Dirichlet(ones(3)))
        y, logjac = with_logabsdet_jacobian(b, zeros(3, 0))
        @test size(y) == (2, 0)
        @test iszero(logjac)
    end

    @testset "Inverse simplex log-Jacobian in the tails" begin
        b = from_unconstrained_vec(Dirichlet(ones(Float32, 2)))
        ladj(t) = last(with_logabsdet_jacobian(b, [t]))
        for t in (-105.0f0, 90.0f0)
            @test ladj(t) ≈ -abs(t)
            @test ForwardDiff.derivative(ladj, t) ≈ -sign(t)
        end
    end

    @testset "Cached simplex gradients" begin
        d = Dirichlet(ones(Float32, 2))
        b = to_unconstrained_vec(d)
        f = x -> only(b(x))
        tape = ReverseDiff.compile(ReverseDiff.GradientTape(f, Float32[0.5, 0.5]))
        for x in (Float32[1, 1.0f-40], Float32[1.0f-40, 1])
            grad = ReverseDiff.gradient!(zeros(Float32, 2), tape, x)
            @test all(isapprox.(grad, [inv(x[1]), -inv(x[2])]))
        end
        g = y -> sum(abs2, inverse(b)(y))
        tape = ReverseDiff.compile(ReverseDiff.GradientTape(g, Float32[1]))
        for y in (Float32[-90], Float32[0], Float32[90])
            grad = ReverseDiff.gradient!(zeros(Float32, 1), tape, y)
            @test all(isapprox.(grad, ForwardDiff.gradient(g, y)))
        end
    end

    @testset "Float32 simplex" begin
        d = Dirichlet(Float32[2, 3, 5])
        x = Float32[0.25, 0.25, 0.5]
        y, logjac = with_logabsdet_jacobian(to_unconstrained_vec(d), x)
        xnew, inv_logjac = with_logabsdet_jacobian(from_unconstrained_vec(d), y)
        @test eltype(y) === eltype(xnew) === Float32
        @test typeof(logjac) === typeof(inv_logjac) === Float32
        @test xnew ≈ x
    end

    for d in multivariates
        expected_zero_allocs = if d isa Union{Dirichlet,MvLogitNormal,MvLogNormal}
            (to_vec, from_vec)
        else
            (to_vec, from_vec, to_unconstrained_vec, from_unconstrained_vec)
        end
        Plaice.test_all(d; expected_zero_allocs=expected_zero_allocs)
    end
end

end # module PlaiceMultivariateTests
