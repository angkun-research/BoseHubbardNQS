# Regenerate and probe the matched periodic DMRG reference without modifying its archive.
using Sockets, SHA, TOML, Random, LinearAlgebra

function slurm_guard()
    haskey(ENV, "SLURM_JOB_ID") && haskey(ENV, "SLURM_JOB_NODELIST") || error("Slurm allocation required")
    nodes = split(readchomp(`scontrol show hostnames $(ENV["SLURM_JOB_NODELIST"])`))
    first(split(gethostname(), '.')) in first.(split.(nodes, '.')) || error("run on a Slurm compute node")
end
slurm_guard()

using ITensors, ITensorMPS
module PeriodicDriver end

function include_driver(driver)
    suppressed = Ref(0)
    Base.include(PeriodicDriver, driver) do expr
        if expr == :(main(ARGS))
            suppressed[] += 1
            return nothing
        end
        return expr
    end
    suppressed[] == 1 || error("expected one production driver entry point")
end

digest(path) = bytes2hex(open(sha256, path))

function overlap(projected, occupations)
    value = projected[1, occupations[1] + 1]
    for site in 2:length(occupations)
        value *= projected[site, occupations[site] + 1]
    end
    return scalar(value)
end

function main(driver, reference_path, L, output)
    reference = TOML.parsefile(reference_path)
    (reference["L"], reference["U_phys"], reference["nmax"], reference["boundary"], reference["chi_requested"]) ==
        (L, 8.0, 6, "periodic", 256) || error("archive reference metadata differs")
    ref = reference["sectors"]["0"]
    ref["converged_sweeps"] || error("archive reference did not converge")
    seed = get(reference, "seed", 123)
    Random.seed!(seed)
    BLAS.set_num_threads(1)
    sites = siteinds("Boson", L; dim=7, conserve_qns=true)
    H = PeriodicDriver.hamiltonian(sites, 8.0, "periodic")
    observer = PeriodicDriver.SweepConvergence(10)
    initial = random_mps(sites, fill("1", L); linkdims=8)
    _, mps = dmrg(H, initial; nsweeps=get(reference, "sweep_limit", 28),
                  maxdim=[32, 64, 96, 128, 192, 256], cutoff=1e-12,
                  noise=[1e-6, 1e-7, 1e-8, 0.0], observer, outputlevel=1,
                  eigsolve_krylovdim=5, eigsolve_maxiter=2)
    length(observer.energies) >= 10 && maximum(abs, diff(observer.energies[end-2:end])) < 1e-10 ||
        error("regenerated MPS did not converge")
    orthogonalize!(mps, 1)
    normalize!(mps)
    energy = real(inner(mps', H, mps))
    observed = PeriodicDriver.measure_correlations(mps, L, "periodic")
    isapprox(observed["particle_count"], L; atol=1e-8, rtol=0) || error("MPS particle count differs")
    abs(energy / L - ref["energy"] / L) <= 1e-7 || error("DMRG E/site differs from archive")
    maximum(abs.(observed["g1"] .- ref["g1"])) <= 1e-5 || error("DMRG G1 differs from archive")

    for s in sites, n in 0:6
        ITensors.val(s, string(n)) == n + 1 || error("unexpected Boson basis indexing")
    end
    projected = [mps[i] * dag(onehot(sites[i] => n + 1)) for i in 1:L, n in 0:2]
    function amplitude(occupations, check)
        direct = overlap(projected, occupations)
        if check
            product = inner(MPS(sites, string.(occupations)), mps)
            # Both contractions must agree before taking a real ratio.
            if isfinite(direct) && isfinite(product)
                isapprox(direct, product; rtol=1e-8, atol=1e-14) || error("product contractions disagree")
            else
                return complex(NaN, NaN)
            end
        end
        return direct
    end
    anchor = amplitude(ones(Int, L), true)
    rows = map(1:(L ÷ 2)) do r
        copies = [amplitude([i == hole ? 0 : i == mod1(hole + d, L) ? 2 : 1 for i in 1:L],
                            hole == 1 && d == r)
                  for hole in 1:L for d in (2r == L ? (r,) : (r, -r))]
        Dict("r" => r, "real" => real.(copies), "imag" => imag.(copies))
    end
    report = Dict("length" => L, "nmax" => 6, "u_phys_over_t" => 8.0, "boundary" => "periodic",
                  "source" => "regenerated_cap256_mps", "reference_path" => reference_path,
                  "reference_sha256" => digest(reference_path), "driver_sha256" => digest(driver),
                  "exporter_sha256" => digest(@__FILE__), "seed" => seed, "chi_requested" => 256,
                  "chi_achieved" => maxlinkdim(mps), "sweeps" => length(observer.energies),
                  "last_truncation" => observer.truncations[end], "energy_per_site" => energy / L,
                  "g1" => observed["g1"], "anchor_real" => real(anchor), "anchor_imag" => imag(anchor),
                  "ITensors" => string(pkgversion(ITensors)), "ITensorMPS" => string(pkgversion(ITensorMPS)),
                  "pairs" => rows)
    ispath(output) && error("choose a new probe output")
    open(output, "w") do io
        TOML.print(io, report; sorted=true)
    end
end

length(ARGS) == 4 || error("usage: mott_pair_mps.jl REPO ARCHIVED_CHI256_TOML LENGTH OUTPUT_TOML")
driver = joinpath(realpath(ARGS[1]), "CriticalBehavior", "src", "dmrg.jl")
include_driver(driver)
main(driver, realpath(ARGS[2]), parse(Int, ARGS[3]), ARGS[4])
