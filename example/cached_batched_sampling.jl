# From the repository root: ./julia-local example/cached_batched_sampling.jl
# Optional arguments are max_entries (0 disables reuse across steps) and a checkpoint path.
#
# Cache strategy
# Julia maps each occupation tuple to its log amplitude for a fixed eight-site,
# Nmax=4 model. Changing the weights invalidates the stored values. The recent
# and previous dictionaries share one cap, max_entries.
#
# Each Metropolis step
# 1. Skip blocked hops. Look up valid proposals in recent, then previous.
#    Use hits directly as proposal log amplitudes.
# 2. Send distinct misses to PyTorch in one nn_values call and share each result
#    among its walkers. chunk_size caps misses per forward pass. With no misses,
#    the step stays in Julia.
# 3. Once every valid walker has its value, promote previous hits if recent has
#    room, then insert the newly evaluated misses into recent.
#
# Before inserting, rotate if recent holds half the cap (rounded up) or the
# total is at the cap. Drop previous, move recent into its place, and start
# recent with the new entry. A one-entry cache replaces its sole entry directly.
#
# Example with max_entries = 4
#   recent = {A}, previous = {B, D}, and walkers propose [B, C, C].
#   B is a hit, and both C proposals share one evaluation. Promote B first.
#   Inserting C rotates the cache, giving recent = {C}, previous = {A, B}.
#   D is evicted, and B survives because it was promoted before the insertion.
#
# Reuse the basic sampler's imports and Metropolis updates.
include("batched_sampling.jl")

# A tuple key keeps its occupation values when the proposal matrix is reused.
const ConfigurationKey = NTuple{DEMO_N_SITES,Int}

# The two generations share one entry limit. recent holds entries added or
# promoted since the last rotation. previous holds the prior generation.
mutable struct LogAmplitudeCache
    recent::Dict{ConfigurationKey,Float64}
    previous::Dict{ConfigurationKey,Float64}
    max_entries::Int
    evictions::Int
end

function LogAmplitudeCache(max_entries)
    max_entries >= 0 || throw(ArgumentError("max_entries must be nonnegative"))
    return LogAmplitudeCache(Dict{ConfigurationKey,Float64}(),
                             Dict{ConfigurationKey,Float64}(), max_entries, 0)
end

# An older hit survives the next rotation if it fits in recent.
function promote_hit!(cache, key)
    length(cache.recent) < cld(cache.max_entries, 2) || return
    value = pop!(cache.previous, key, nothing)
    value === nothing || (cache.recent[key] = value)
    return nothing
end

# Store a distinct miss. Only these inserts can trigger eviction.
function store_miss!(cache, key, log_amplitude)
    cache.max_entries == 0 && return
    # Make room for a new key when recent reaches half the cap (rounded up)
    # or both generations together reach the cap.
    if cache.max_entries == 1
        # A one-entry cache replaces its current entry directly.
        cache.evictions += length(cache.recent)
        empty!(cache.recent)
    elseif length(cache.recent) == cld(cache.max_entries, 2) ||
           length(cache.recent) + length(cache.previous) == cache.max_entries
        cache.evictions += length(cache.previous)
        empty!(cache.previous)
        # The former recent dictionary becomes previous. Reuse the emptied one.
        cache.recent, cache.previous = cache.previous, cache.recent
    end
    cache.recent[key] = log_amplitude
    return nothing
end

# Reuse scratch space for the misses. A miss column has the same index in
# miss_keys, miss_configurations, and the results returned by PyTorch.
# walker_miss_columns holds 0 for hits and blocked hops.
function proposal_buffers(configurations)
    n_walkers = size(configurations, 2)
    return (;
        miss_keys=ConfigurationKey[],
        miss_columns=Dict{ConfigurationKey,Int}(),
        walker_miss_columns=zeros(Int, n_walkers),
        miss_configurations=similar(configurations),
        older_hits=ConfigurationKey[],
    )
end

# Fill output in walker order with log amplitudes for the valid proposals.
function cached_log_amplitudes!(evaluate, output, configurations, valid_moves, cache, batch)
    size(configurations, 1) == DEMO_N_SITES || throw(DimensionMismatch("Expected $DEMO_N_SITES sites"))
    empty!(batch.miss_keys)
    empty!(batch.miss_columns)
    empty!(batch.older_hits)
    fill!(batch.walker_miss_columns, 0)
    hits = valid_proposals = 0

    # 1. Fill hits directly. Only misses need a column in the PyTorch batch.
    for walker in eachindex(valid_moves)
        valid_moves[walker] || continue  # The acceptance step skips blocked hops.
        valid_proposals += 1
        key = ntuple(site -> configurations[site, walker], Val(DEMO_N_SITES))
        if cache.max_entries > 0
            value = get(cache.recent, key, nothing)
            if value === nothing
                value = get(cache.previous, key, nothing)
                if value !== nothing
                    # Defer promotion until every walker has its result.
                    push!(batch.older_hits, key)
                end
            end
            if value !== nothing
                output[walker] = value
                hits += 1
                continue
            end
        end
        # Walkers proposing the same miss share one inference column.
        column = get(batch.miss_columns, key, 0)
        if column == 0
            push!(batch.miss_keys, key)
            column = length(batch.miss_keys)
            batch.miss_columns[key] = column
            @views batch.miss_configurations[:, column] .= configurations[:, walker]
        end
        batch.walker_miss_columns[walker] = column
    end

    # 2. Evaluate distinct misses together and return each value to its walkers.
    # With no misses, the step stays in Julia.
    n_misses = length(batch.miss_keys)
    miss_values = nothing
    if n_misses > 0
        miss_values = evaluate(@view batch.miss_configurations[:, 1:n_misses])
        length(miss_values) == n_misses || throw(DimensionMismatch("Expected one log amplitude per miss"))
        for (walker, column) in pairs(batch.walker_miss_columns)
            column == 0 && continue
            output[walker] = miss_values[column]
        end
    end

    # 3. Promote older hits before new entries can rotate the cache.
    for key in batch.older_hits
        promote_hit!(cache, key)
    end
    if cache.max_entries > 0 && miss_values !== nothing
        for (key, value) in zip(batch.miss_keys, miss_values)
            store_miss!(cache, key, value)
        end
    end

    # Each valid proposal is a cache hit, an evaluated miss, or a repeated miss.
    duplicate_misses = valid_proposals - hits - n_misses
    return (; hits, duplicate_misses, evaluated=n_misses, valid_proposals)
end

# Run Metropolis sampling with one cache shared across walkers.
# n_walkers sets the proposals per step, max_entries limits stored configurations,
# and chunk_size limits misses per PyTorch forward pass.
function sample_cached_walkers(model; max_entries=1024, n_walkers=32, n_steps=100,
                               chunk_size=16, seed=123)
    n_walkers > 0 && n_steps > 0 || throw(ArgumentError("n_walkers and n_steps must be positive"))
    chunk_size > 0 || throw(ArgumentError("chunk_size must be positive"))
    n_sites, nmax = DEMO_N_SITES, DEMO_NMAX
    rng = Xoshiro(seed)
    cache = LogAmplitudeCache(max_entries)
    evaluate(configs) = nn_values(model, configs; nmax=nmax, chunk_size=chunk_size)

    # Each column is one walker. logpsi holds the walkers' current log amplitudes.
    configurations = ones(Int, n_sites, n_walkers)
    proposals = similar(configurations)
    valid_moves = trues(n_walkers)
    logpsi = Vector{Float64}(undef, n_walkers)
    proposal_logpsi = similar(logpsi)
    batch = proposal_buffers(configurations)

    # All starting columns are valid and identical, so one evaluation covers them all.
    initial = cached_log_amplitudes!(evaluate, logpsi, configurations, valid_moves, cache, batch)
    # Count Metropolis work separately from setup.
    accepted = hits = duplicate_misses = evaluated = inference_calls = forward_passes = 0
    valid_proposals = 0

    for _ in 1:n_steps
        propose_hops!(rng, proposals, configurations, valid_moves, nmax)
        stats = cached_log_amplitudes!(evaluate, proposal_logpsi, proposals, valid_moves, cache, batch)
        accepted += accept_hops!(rng, configurations, logpsi, proposals, proposal_logpsi, valid_moves)
        hits += stats.hits
        duplicate_misses += stats.duplicate_misses
        evaluated += stats.evaluated
        valid_proposals += stats.valid_proposals
        # A single bridge call can contain multiple PyTorch forward passes.
        inference_calls += stats.evaluated > 0
        forward_passes += cld(stats.evaluated, chunk_size)
    end

    @assert all(sum(configurations; dims=1) .== n_sites)
    cache_entries = length(cache.recent) + length(cache.previous)
    @assert cache_entries <= max_entries
    return (; configurations, logpsi, accepted, attempts=n_steps * n_walkers,
            initial_evaluated=initial.evaluated, valid_proposals, hits, duplicate_misses,
            evaluated, inference_calls, forward_passes, cache_entries, evictions=cache.evictions)
end

# Run the demo from the shell, or include this file and call sample_cached_walkers from Julia.
if abspath(PROGRAM_FILE) == @__FILE__
    max_entries = isempty(ARGS) ? 1024 : tryparse(Int, ARGS[1])
    max_entries === nothing && error("Pass the cache capacity first and the optional checkpoint path second.")
    checkpoint = length(ARGS) < 2 ? joinpath(@__DIR__, "batched_sampling.pt") : ARGS[2]
    isfile(checkpoint) || error("Checkpoint not found: $checkpoint")
    # Use device="auto" to select CUDA when available.
    model = load_nn(checkpoint; device="cpu")
    result = sample_cached_walkers(model; max_entries)

    println("Configurations evaluated at initialization: ", result.initial_evaluated)
    println("Fraction of attempted hops accepted = ", result.accepted / result.attempts)
    println("Valid proposals during sampling: ", result.valid_proposals, " / ", result.attempts)
    println("Cache entries: ", result.cache_entries, " / ", max_entries,
            " (", result.evictions, " evicted)")
    println("Walker proposals served from the cache: ", result.hits)
    println("Duplicate misses grouped during sampling: ", result.duplicate_misses)
    println("Configurations evaluated during sampling: ", result.evaluated,
            " in ", result.inference_calls, " Julia-to-Python calls and ",
            result.forward_passes, " PyTorch forward passes")
end
