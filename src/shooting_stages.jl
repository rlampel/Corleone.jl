"""
$(TYPEDEF)

A vectorizer that packs like `vectorize` and then reorders the packed columns.
Packed column `j` holds the column `permutation[j]` of `vectorize`. Parameters,
bounds, and integrality masks are reordered consistently, so the vectorizer can be
passed to [`pack`](@ref), `OptimizationProblem`, and the sparsity helpers. Use
[`stagewise_vectorizer`](@ref) to obtain the stage-wise order of a shooting problem.

# Fields
$(FIELDS)
"""
struct PermutedVectorizer{V}
    "The vectorizer defining the original column order."
    vectorize::V
    "Original column of each packed column."
    permutation::Vector{Int}
    "Packed column of each original column, `invperm(permutation)`."
    inverse::Vector{Int}
    function PermutedVectorizer(vectorize::V, permutation::AbstractVector{<:Integer}) where {V}
        isperm(permutation) || throw(ArgumentError("The column order must be a permutation."))
        permutation = collect(Int, permutation)
        return new{V}(vectorize, permutation, invperm(permutation))
    end
end

"""
$(TYPEDEF)

Restores a parameter container from a vector packed by a [`PermutedVectorizer`](@ref).

# Fields
$(FIELDS)
"""
struct PermutedReconstruct{R}
    "The reconstruction of the original vectorizer."
    reconstruct::R
    "Packed column of each original column."
    inverse::Vector{Int}
end

(r::PermutedReconstruct)(q) = r.reconstruct(q[r.inverse])

function pack(v::PermutedVectorizer, ps)
    initial, reconstruct = pack(v.vectorize, ps)
    length(initial) == length(v.permutation) || throw(
        DimensionMismatch(
            "The column order covers $(length(v.permutation)) columns, but $(length(initial)) were packed; rebuild the vectorizer after changing the parameter layout."
        )
    )
    return initial[v.permutation], PermutedReconstruct(reconstruct, v.inverse)
end

"""
$(SIGNATURES)

Return the multiple-shooting stage structure of a prepared `ShootingLayer` problem
in terms of packed columns and constraint rows.

Stages start at the problem start and at every interior segment start where all
states are reset by tunable initial values (a full-state shooting node). Each stage
is a NamedTuple with

- `dependent`: the packed columns of the shooting node values starting the stage,
  ordered by state index. The first stage has none.
- `free`: all other columns read by the stage's segments, sorted. These are active
  parameter and control values, initial values at the problem start, and partial
  resets. Columns that no segment reads (for example values assigned at the final
  time) belong to the final stage.
- `matching`: the rows of [`optimization_constraints`](@ref) holding the stage's
  state matching residuals `s_k - x(t_k)`, in the same state order as `dependent`.
  The first stage has an empty range.

The matching rows of a stage depend only on the columns of the preceding stage and
on its own `dependent` columns, with the identity as Jacobian block of the latter.
Shooting node values therefore must use the identity (bounded) transform.

Throw `ArgumentError` when a column is read by several stages, which happens for
parameters and control intervals spanning a shooting node. Split them with
[`add_parameter_segments!`](@ref) first. Columns follow `pack(vectorize, ps)`;
pass the same `vectorize`, `ps`, and `st` as to `OptimizationProblem`.
See [`stagewise_vectorizer`](@ref) for a column order with contiguous stages.
"""
function shooting_stages(
        @nospecialize(prob::CorleoneDynamicOptProblem); vectorize = default_vectorizer(),
        ps = prob.ps, st = prob.st
    )
    layer = prob.layer
    layer isa ShootingLayer || throw(ArgumentError("Shooting stages require a problem built from a ShootingLayer."))
    initial, reconstruct = pack(vectorize, ps)
    ncolumns = length(initial)
    ids = dependency_column_ids(prob, reconstruct, ncolumns, st)
    state = optimization_state(layer, st, prob.evaluation_grid)
    tstops = state.timestops
    t0 = first(layer.problem.tspan)
    initialconditions = layer.initialcondition.initialconditions
    nstates = sum(length, layer.initialcondition.indices; init = 0)
    # Constraint rows: user outputs first, then shooting equalities in segment order.
    row = sum(length, prob.constraints; init = 0)
    stage_of = zeros(Int, ncolumns)
    stages = @NamedTuple{dependent::Vector{Int}, free::Vector{Int}, matching::UnitRange{Int}}[]
    function assign!(column, stage)
        if stage_of[column] == 0
            stage_of[column] = stage
        elseif stage_of[column] != stage
            throw(ArgumentError("Packed column $column is read by shooting stages $(stage_of[column]) and $stage. Split parameters and controls at shooting nodes with add_parameter_segments! before querying stages."))
        end
        return nothing
    end
    for (segment, t) in enumerate(tstops[1:(end - 1)])
        # Tunable reset columns at this segment start, by state index.
        columns = zeros(Int, nstates)
        linear = trues(nstates)
        for (k, name) in enumerate(keys(initialconditions))
            ic = initialconditions[name]
            ic isa InitialCondition || continue
            ic_state = state.initialcondition.initialconditions[name]
            resets_variable(ic, ic_state, t) || continue
            position = ic_state.lookup.collection[t]
            ic_ids = getproperty(ids.initialcondition.initialconditions, name)
            for (member, i) in enumerate(layer.initialcondition.indices[k])
                member_name = ic.parameter isa NamedTuple ? keys(ic.parameter)[member] : nothing
                collection = isnothing(member_name) ? ic.parameter : ic.parameter[member_name]
                collection isa FixedLayer && continue
                parameter_ids = isnothing(member_name) ? ic_ids.parameter : getproperty(ic_ids.parameter, member_name)
                columns[i] = Int(parameter_ids.ps[position])
                linear[i] = collection_transform(collection) isa BoundedTransform
            end
        end
        tunable = filter(!iszero, columns)
        # Assignments at the problem start are free values without matching rows.
        matching = segment > 1 && t != t0
        if isempty(stages)
            push!(stages, (; dependent = Int[], free = Int[], matching = 1:0))
        elseif matching && nstates > 0 && length(tunable) == nstates
            all(linear) || throw(ArgumentError("Shooting node values at t = $t must use the identity (bounded) transform, so that matching residuals are linear in them."))
            push!(stages, (; dependent = columns, free = Int[], matching = (row + 1):(row + nstates)))
        end
        # Partial resets are free values of the current stage.
        foreach(column -> assign!(column, length(stages)), tunable)
        matching && (row += length(tunable))
        foreach(column -> assign!(column, length(stages)), active_parameter_columns(layer.parameter, ids.parameter, state.parameter, t))
    end
    row - sum(length, prob.constraints; init = 0) + number_of_parameter_constraints(layer.parameter, state.parameter) == prob.nshooting ||
        throw(ArgumentError("Shooting layout changed; reconstruct CorleoneDynamicOptProblem."))
    stage_of[stage_of .== 0] .= length(stages)
    for (k, stage) in enumerate(stages)
        dependent = BitSet(stage.dependent)
        append!(stage.free, filter(column -> stage_of[column] == k && column ∉ dependent, 1:ncolumns))
    end
    return stages
end

"""
$(SIGNATURES)

Return a [`PermutedVectorizer`](@ref) that orders the packed columns stage by stage,
each stage's `dependent` columns before its `free` columns, as reported by
[`shooting_stages`](@ref). Pass it as `vectorize` to `OptimizationProblem` and to
`shooting_stages` to obtain contiguous column ranges, as required by
structure-exploiting solvers such as condensing SQP methods. Optimizer solutions
are in this order; restore named parameters with the reconstruction returned by
`pack(vectorizer, ps)`. Rebuild the vectorizer after changing the parameter layout.
"""
function stagewise_vectorizer(
        @nospecialize(prob::CorleoneDynamicOptProblem); vectorize = default_vectorizer(),
        ps = prob.ps, st = prob.st
    )
    stages = shooting_stages(prob; vectorize, ps, st)
    order = reduce(vcat, (vcat(stage.dependent, stage.free) for stage in stages); init = Int[])
    return PermutedVectorizer(vectorize, order)
end
