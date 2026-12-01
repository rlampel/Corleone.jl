using Test, Corleone, LuxCore, OrdinaryDiffEqTsit5, StableRNGs, ComponentArrays
using ForwardDiff: jacobian
using TransformVariables: asℝ₊
const OptimizationProblem = Corleone.SciMLBase.OptimizationProblem
const AutoForwardDiff = Corleone.SciMLBase.ADTypes.AutoForwardDiff

function lotka!(du, u, p, t)
    du[1] = u[1] - p[1] * u[1] * u[2] - 0.4 * p[2] * u[1]
    du[2] = -u[2] + u[1] * u[2] - 0.2 * p[2] * u[2]
    du[3] = (u[1] - 1.0)^2 + (u[2] - 1.0)^2
    return nothing
end
problem = ODEProblem(lotka!, [0.5, 0.7, 0.0], (0.0, 4.0), [1.0, 0.0]; abstol = 1.0e-10, reltol = 1.0e-10)
nodes = [1.0, 2.0, 3.0]
control = Tunable(2; kind = Val(:parameter), default = 0.5, lowerbound = 0.0, upperbound = 1.0) => collect(0.5:0.5:3.5)
lift(i, grid = nodes) = Tunable(i; kind = Val(:variable), lowerbound = 0.0, upperbound = 2.0) => grid
lifted = (lift(1), lift(2), lift(3))

function stage_problem(definitions...)
    layer = ShootingLayer(problem, Tsit5(), definitions...; controls = [2], quadratures = [3])
    ps, st = LuxCore.setup(StableRNG(1), layer)
    ps, st = add_parameter_segments!(layer, ps, st)
    return CorleoneDynamicOptProblem(layer, :(u₃(4.0)), :(u₁(4.0)); ps, st, lcons = [0.0], ucons = [2.0])
end

constraint_jacobian(prob, vectorize) = begin
    q, reconstruct = pack(vectorize, prob.ps)
    jacobian(x -> optimization_constraints(prob, reconstruct(x), prob.st), q)
end

@testset "Stages partition columns and matching rows" begin
    prob = stage_problem(control, lifted...)
    stages = shooting_stages(prob)
    q, _ = pack(default_vectorizer(), prob.ps)
    @test length(stages) == 4
    @test isempty(first(stages).dependent)
    @test isempty(first(stages).matching)
    @test all(stage -> length(stage.dependent) == 3 && length(stage.matching) == 3, stages[2:end])
    # Every column belongs to exactly one stage.
    @test sort(reduce(vcat, [vcat(s.dependent, s.free) for s in stages])) == eachindex(q)
    # One user row, then the state matchings, then three global-parameter copies.
    @test [s.matching for s in stages[2:end]] == [2:4, 5:7, 8:10]
    @test prob.nshooting == 12

    J = constraint_jacobian(prob, default_vectorizer())
    for k in 2:length(stages)
        stage, previous = stages[k], stages[k - 1]
        rows = stage.matching
        # Matching residuals are s_k - x(t_k): identity in the stage's node values.
        @test J[rows, stage.dependent] == [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0]
        # They read only the preceding stage and the node values.
        allowed = vcat(previous.dependent, previous.free, stage.dependent)
        @test iszero(J[rows, setdiff(eachindex(q), allowed)])
    end
    # The terminal user constraint reads only the last stage.
    last_stage = last(stages)
    @test iszero(J[1, setdiff(eachindex(q), vcat(last_stage.dependent, last_stage.free))])
end

@testset "Stagewise vectorizer orders stages contiguously" begin
    prob = stage_problem(control, lifted...)
    vectorize = stagewise_vectorizer(prob)
    @test vectorize isa PermutedVectorizer
    stages = shooting_stages(prob; vectorize)
    order = reduce(vcat, [vcat(s.dependent, s.free) for s in stages])
    @test order == 1:length(order)
    @test [s.matching for s in stages] == [s.matching for s in shooting_stages(prob)]

    q, reconstruct = pack(default_vectorizer(), prob.ps)
    p, restore = pack(vectorize, prob.ps)
    @test p == q[vectorize.permutation]
    @test ComponentArray(restore(p)) == ComponentArray(prob.ps)
    # Equal up to integrator noise: dual partials take part in adaptive step control.
    @test constraint_jacobian(prob, vectorize) ≈ constraint_jacobian(prob, default_vectorizer())[:, vectorize.permutation] rtol = 1.0e-6
    @test constraint_jacobian_sparsity(prob; vectorize) == constraint_jacobian_sparsity(prob)[:, vectorize.permutation]
    @test lagrangian_hessian_sparsity(prob; vectorize) == lagrangian_hessian_sparsity(prob)[vectorize.permutation, vectorize.permutation]

    plain = OptimizationProblem(prob, AutoForwardDiff())
    ordered = OptimizationProblem(prob, AutoForwardDiff(); vectorize)
    @test ordered.u0 == plain.u0[vectorize.permutation]
    @test ordered.lb == plain.lb[vectorize.permutation]
    @test ordered.ub == plain.ub[vectorize.permutation]
    @test ordered.f(ordered.u0, ordered.p) == plain.f(plain.u0, plain.p)

    @test_throws ArgumentError PermutedVectorizer(default_vectorizer(), [1, 1, 2])
    @test_throws DimensionMismatch pack(PermutedVectorizer(default_vectorizer(), [2, 1]), prob.ps)
end

@testset "Parameters spanning shooting nodes are rejected" begin
    layer = ShootingLayer(problem, Tsit5(), control, lifted...; controls = [2], quadratures = [3])
    ps, st = LuxCore.setup(StableRNG(1), layer)
    prob = CorleoneDynamicOptProblem(layer, :(u₃(4.0)); ps, st)
    @test_throws ArgumentError shooting_stages(prob)
end

@testset "Partial resets and values at the final time" begin
    # u₁ is additionally reset inside the second stage and at the final time.
    prob = stage_problem(control, lift(1, [1.0, 1.5, 2.0, 3.0, 4.0]), lift(2), lift(3))
    stages = shooting_stages(prob)
    @test length(stages) == 4
    # Stage 2 matchings precede the partial reset row, stage 3 matchings follow it.
    @test [s.matching for s in stages[2:end]] == [2:4, 6:8, 9:11]
    q, reconstruct = pack(default_vectorizer(), prob.ps)
    ids = reconstruct(collect(eachindex(q))).initialcondition.initialconditions.u₁.parameter.ps
    J = constraint_jacobian(prob, default_vectorizer())
    # The partial reset is a free value of stage 2 with its own matching row.
    @test ids[2] in stages[2].free
    @test J[5, ids[2]] == 1.0
    @test !any(s -> 5 in s.matching, stages)
    # Assignments at the final time start no segment and are unread.
    @test iszero(J[:, ids[5]])
    @test ids[5] in last(stages).free
end

@testset "Transformed shooting nodes are rejected" begin
    transformed = (Tunable(i; kind = Val(:variable), default = 1.0, transform = asℝ₊) => nodes for i in 1:3)
    prob = stage_problem(control, transformed...)
    @test_throws ArgumentError shooting_stages(prob)
end

@testset "Single shooting has one stage" begin
    layer = ShootingLayer(problem, Tsit5(), control; controls = [2], quadratures = [3])
    ps, st = LuxCore.setup(StableRNG(1), layer)
    prob = CorleoneDynamicOptProblem(layer, :(u₃(4.0)); ps, st)
    stages = shooting_stages(prob)
    q, _ = pack(default_vectorizer(), prob.ps)
    @test length(stages) == 1
    @test only(stages).free == eachindex(q)
    @test isempty(only(stages).dependent)
end
