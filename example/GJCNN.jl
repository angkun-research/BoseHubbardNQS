using BoseHubbardNQS

# BKT reference (U_model/t = 3.275), periodic, unit-filled L=16 ring, Nmax=6. The checkpoint stores the CNN width.
model = load_nn(joinpath(@__DIR__, "..", "data", "gj_cnn_BKT_L16.pt"))
uniform = ones(Int, 16)
pair = copy(uniform)
pair[1:2] = [2, 0]

logψ = nn_value(model, uniform)
values = nn_values(model, hcat(uniform, pair))
@assert all(isfinite, values) && isapprox(values[1], logψ; atol=1e-5)
println("Unnormalized log amplitudes (uniform, particle-hole pair) = ", values)
println("Amplitude ratio ψ(pair)/ψ(uniform) = ", exp(values[2] - logψ))
