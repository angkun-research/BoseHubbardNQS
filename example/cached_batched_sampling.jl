# From the repository root: ./julia-local example/cached_batched_sampling.jl
# Optional arguments are max_entries (0 disables reuse across steps) and a checkpoint path.
#
# Cache strategy (CLOCK)
# Julia maps each occupation tuple to its log amplitude for a fixed eight-site,
# Nmax=4 model. Changing the weights invalidates the stored values. A dictionary
# maps keys to slots in a circular buffer of at most max_entries entries.
#
# Each Metropolis step
# 1. Skip blocked hops. Use cache hits directly as proposal log amplitudes.
# 2. Send distinct misses to PyTorch in one nn_values call and share each result
#    among its walkers. chunk_size caps misses per forward pass. With no misses,
#    the step stays in Julia.
# 3. Once every valid walker has its value, mark all hit slots as reused, then
#    insert the newly evaluated misses with their reuse bits clear.
#
# Fill unused slots on demand. When full, the eviction pointer clears the reuse
# bit at each marked slot it passes, giving that entry a second chance. It
# replaces the first unmarked entry and advances to the next slot.
#
# Example with max_entries = 3
# Slot numbers stay fixed. The hand points to the next slot to inspect when
# the cache is full. It follows 1 -> 2 -> 3 -> 1. A * marks a reused entry.
#
#   Event           Slots after event  Hand  What happened
#   Fill A, B, C     [A,  B,  C ]         1    New entries start unmarked.
#   Hit A            [A*, B,  C ]         1    Mark A. The hand stays put.
#   Insert D         [A,  D,  C ]         3    Clear A's mark, skip A, replace B.
#   Hit D            [A,  D*, C ]         3    Mark D. The hand stays put.
#   Insert E         [A,  D*, E ]         1    Replace C and wrap to slot 1.
#   Insert F         [F,  D*, E ]         2    Replace A, now unmarked.
#   Insert G         [F,  D,  G ]         1    Clear D's mark, skip D, replace E.
#   Hit F, D, G      [F*, D*, G*]         1    Mark every slot.
#   Insert H         [H,  D,  G ]         2    Clear all marks in one lap, replace F.
#
# A second chance lasts one pass of the hand. A survived the insertion of D,
# then F replaced it when the hand came back and A's bit was still clear.
#
# Reuse the basic sampler's imports and Metropolis updates.
include("batched_sampling.jl")

# A tuple key keeps its occupation values when the proposal matrix is reused.
const ConfigurationKey = NTuple{DEMO_N_SITES,Int}

# Slot arrays grow together until full, then the pointer reuses slots in place.
# K is the key type, so larger systems can use packed keys with the same policy.
mutable struct LogAmplitudeCache{K}
    slot_of::Dict{K,Int}  # Find the slot for a configuration key.
    keys::Vector{K}      # Find the old key when replacing a slot.
    values::Vector{Float64}
    reused::BitVector    # One bit per slot, set on a hit.
    hand::Int            # Next slot to consider for eviction.
    max_entries::Int
    evictions::Int
end

function LogAmplitudeCache(::Type{K}, max_entries) where {K}
    max_entries >= 0 || throw(ArgumentError("max_entries must be nonnegative"))
    return LogAmplitudeCache(Dict{K,Int}(), K[], Float64[], falses(0), 1, max_entries, 0)
end

# Store a distinct miss, replacing exactly one entry only when full.
function store_miss!(cache, key, log_amplitude)
    cache.max_entries == 0 && return nothing
    if length(cache.keys) < cache.max_entries
        push!(cache.keys, key)
        push!(cache.values, log_amplitude)
        push!(cache.reused, false)
        cache.slot_of[key] = length(cache.keys)
        return nothing
    end

    # A full lap clears every mark, so the scan always finds an unmarked slot.
    while cache.reused[cache.hand]
        cache.reused[cache.hand] = false
        cache.hand = mod1(cache.hand + 1, cache.max_entries)
    end
    slot = cache.hand
    delete!(cache.slot_of, cache.keys[slot])
    cache.keys[slot] = key
    cache.values[slot] = log_amplitude
    cache.slot_of[key] = slot
    cache.hand = mod1(slot + 1, cache.max_entries)
    cache.evictions += 1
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
        hit_slots=Int[],
    )
end

# Fill output in walker order with log amplitudes for the valid proposals.
function cached_log_amplitudes!(evaluate, output, configurations, valid_moves, cache, batch)
    size(configurations, 1) == DEMO_N_SITES || throw(DimensionMismatch("Expected $DEMO_N_SITES sites"))
    empty!(batch.miss_keys)
    empty!(batch.miss_columns)
    empty!(batch.hit_slots)
    fill!(batch.walker_miss_columns, 0)
    hits = valid_proposals = 0

    # 1. Read cache hits without changing the cache. Pack only misses for PyTorch.
    for walker in eachindex(valid_moves)
        valid_moves[walker] || continue  # The acceptance step skips blocked hops.
        valid_proposals += 1
        key = ntuple(site -> configurations[site, walker], Val(DEMO_N_SITES))
        if cache.max_entries > 0
            slot = get(cache.slot_of, key, 0)
            if slot != 0
                output[walker] = cache.values[slot]
                push!(batch.hit_slots, slot)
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

    # 3. Mark hits before insertions can replace the entries in those slots.
    for slot in batch.hit_slots
        cache.reused[slot] = true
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
    cache = LogAmplitudeCache(ConfigurationKey, max_entries)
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
    cache_entries = length(cache.keys)
    @assert cache_entries == min(max_entries, initial.evaluated + evaluated)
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
