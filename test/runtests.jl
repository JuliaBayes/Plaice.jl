module PlaiceTests

using Plaice
using Test

# The product tests are slow, so CI runs them in a separate job from everything else. By
# default (e.g. when running locally), all tests are run.
const GROUP = get(ENV, "GROUP", "All")
GROUP in ("All", "Product", "Others") ||
    error("Unknown test group: $GROUP (expected All, Product, or Others)")

# gives loads of errors on Windows CI
if !Sys.iswindows()
    import Pkg
    Pkg.add("Reactant")
end

@testset "Plaice.jl" begin
    if GROUP in ("All", "Others")
        include("interface.jl")
        include("distributions/univariate.jl")
        include("distributions/multivariate.jl")
        include("distributions/matrix.jl")
        include("distributions/reshaped.jl")
        include("distributions/cholesky.jl")
        include("distributions/order.jl")
        if !Sys.iswindows()
            include("reactant.jl")
        end
    end
    if GROUP in ("All", "Product")
        include("distributions/product.jl")
    end
end

end # module PlaiceTests
