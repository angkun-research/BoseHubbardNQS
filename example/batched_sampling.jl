# Run from the repository root: ./julia-local example/batched_sampling.jl
# In the Julia REPL, include this file and call sample_walkers("example/batched_sampling.pt").
# The bundled checkpoint is an untrained FCNet for demonstrating the sampler.
# To use your own 1D checkpoint, pass its path as the first argument.
# The checkpoint must have eight sites and an occupation cutoff of four.
using BoseHubbardNQS
using Random

const DEMO_N_SITES = 8
const DEMO_NMAX = 4

function propose_hops!(rng, proposals, configurations, valid_moves, nmax)
    # copyto!(destination, source) overwrites the existing destination.
    # Reuse this matrix each step while keeping the current walkers intact.
    copyto!(proposals, configurations)
    n_sites = size(configurations, 1)
    for walker in axes(configurations, 2)
        source = rand(rng, 1:n_sites)
        # Wrap a nonzero offset around the site indices to choose
        # a different destination uniformly.
        destination = mod1(source + rand(rng, 1:(n_sites - 1)), n_sites)
        # A hop is blocked when the source is empty or the destination is full.
        valid_moves[walker] = configurations[source, walker] > 0 &&
                              configurations[destination, walker] < nmax
        if valid_moves[walker]
            proposals[source, walker] -= 1
            proposals[destination, walker] += 1
        end
    end
end

function accept_hops!(rng, configurations, logpsi, proposals, proposal_logpsi, valid_moves)
    accepted = 0
    for walker in axes(configurations, 2)
        valid_moves[walker] || continue
        # An allowed hop and its reverse are equally likely to be proposed.
        # The target weight is |ψ|², so the log weight ratio is twice the
        # log-amplitude difference. Accept with min(1, new_weight/old_weight)
        # by comparing its logarithm with log of a uniform random draw.
        log_weight_ratio = 2 * (proposal_logpsi[walker] - logpsi[walker])
        if log(rand(rng)) < min(0.0, log_weight_ratio)
            # @views lets us copy the accepted column in place.
            @views configurations[:, walker] .= proposals[:, walker]
            logpsi[walker] = proposal_logpsi[walker]
            accepted += 1
        end
    end
    return accepted
end

function sample_walkers(checkpoint)
    n_sites = DEMO_N_SITES
    nmax = DEMO_NMAX  # Maximum occupation per site.
    n_bosons = n_sites  # Start with one boson per site.
    n_walkers = 32
    n_steps = 100
    # Smaller chunks reduce temporary PyTorch memory. Here, one nn_values call
    # evaluates 32 walkers in two forward passes of 16 and returns one vector.
    chunk_size = 16
    rng = Xoshiro(123)

    isfile(checkpoint) || error("Checkpoint not found: $checkpoint")
    # Load the Python model through PythonCall and run inference on the CPU.
    model = load_nn(checkpoint; device="cpu")

    # Rows are sites and columns are walkers. Entries are occupations in 0:nmax.
    configurations = ones(Int, n_sites, n_walkers)
    proposals = similar(configurations)
    valid_moves = falses(n_walkers)

    # nn_values returns one Float64 log amplitude per column, in column order.
    # Keep these values so later calls only need to evaluate the proposals.
    # Passing nmax checks that the model's occupation cutoff matches the example.
    logpsi = nn_values(model, configurations; nmax=nmax, chunk_size=chunk_size)
    accepted = 0

    for _ in 1:n_steps
        propose_hops!(rng, proposals, configurations, valid_moves, nmax)
        # Blocked columns still hold their current configurations, keeping the
        # batch shape fixed. Evaluate the batch in one Julia-to-Python call.
        proposal_logpsi = nn_values(model, proposals; nmax=nmax, chunk_size=chunk_size)
        accepted += accept_hops!(rng, configurations, logpsi, proposals, proposal_logpsi, valid_moves)
    end

    # Summing over sites gives one particle count per column.
    @assert all(sum(configurations; dims=1) .== n_bosons)
    println("Fraction of attempted hops accepted = ", accepted / (n_steps * n_walkers))
    println("Final configurations of the first four walkers (one per column)")
    display(configurations[:, 1:4])
end

if abspath(PROGRAM_FILE) == @__FILE__
    checkpoint = isempty(ARGS) ? joinpath(@__DIR__, "batched_sampling.pt") : ARGS[1]
    sample_walkers(checkpoint)
end
