using DelimitedFiles
using Plots
using Random
using StochasticDiffEq

function deterministic!(du, u, p, t)
	x, y, ϵ = u
	μ, σ, f, τ = p
	du[1] = y
	du[2] = μ * y + σ * ϵ * y - x^2 * y - x + f * ϵ
	du[3] = -ϵ / τ
end

function drift!(du, u, p, t)
	x, y, ϵ = u
	μ, σ, f, τ = p
	du[1] = 0.0
	du[2] = 0.0
	du[3] = sqrt(2 / τ)
end

function vdp_solve(μ, x_0, v_0, σ, f, τ, dt, seed, sample_dt)
	rng = Xoshiro(seed)
	p = [μ, σ, f, τ]
	sde_prob = SDEProblem(deterministic!, drift!, [x_0, v_0, 0.0], (0.0, 3000.0), p)
	sol = solve(sde_prob, EM(); dt=dt, adaptive=false, saveat=sample_dt, rng=rng)

	keep_idx = sol.t .>= 500
	t_ret = sol.t[keep_idx] .- 500
	x_ret = sol[1, keep_idx]

	return t_ret, x_ret
end

const μ_vals = collect(-2:0.02:5)
const x_0, v_0 = 0.01, 0
const σ = 0.08
const f = 0.005
const τ = 20
const dt = 0.01
const seed = 3
const sample_dt = 0.2

t_ref, _ = vdp_solve(μ_vals[1], x_0, v_0, σ, f, τ, dt, seed, sample_dt)

# Clean floating-point representation (avoids binary artifacts like 0.6000000000000001)
t_clean = round.(t_ref; digits=6)
header = permutedims(["mu"; string.(t_clean)])

rows = Matrix{Float64}(undef, length(μ_vals), 1 + length(t_clean))
for (idx, μ) in enumerate(μ_vals)
	_, x_ret = vdp_solve(μ, x_0, v_0, σ, f, τ, dt, seed, sample_dt)
	rows[idx, 1] = μ
	rows[idx, 2:end] = x_ret
end

open("supercritial_vdp_x_timeseries.csv", "w") do io
	writedlm(io, header, ',')
	writedlm(io, rows, ',')
end
