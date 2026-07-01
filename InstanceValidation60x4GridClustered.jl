module InstanceValidation60x4GridClustered

using Random
using ..Types: Instance
using ..RhoLambda: compute_rho

export build_validation_60x4_grid_clustered_instance,
       build_validation_60x4_grid_clustered_2mct_instance,
       build_validation_60x4_grid_clustered_1mct_instance,
       build_validation_60x4_grid_clustered_nomct_instance,
       build_validation_60x4_grid_aligned_instance,
       build_validation_60x4_grid_aligned_2mct_instance,
       build_validation_60x4_grid_aligned_1mct_instance,
       build_validation_60x4_grid_aligned_nomct_instance,
       build_validation_60x4_grid_fullymisaligned_instance,
       build_validation_60x4_grid_fullymisaligned_2mct_instance,
       build_validation_60x4_grid_fullymisaligned_1mct_instance,
       build_validation_60x4_grid_fullymisaligned_nomct_instance,
       build_validation_60x4_grid_clustered_20ev_2mct_instance,
       build_validation_60x4_grid_clustered_20ev_1mct_instance,
       build_validation_60x4_grid_clustered_20ev_nomct_instance,
       build_validation_60x4_grid_aligned_20ev_2mct_instance,
       build_validation_60x4_grid_aligned_20ev_1mct_instance,
       build_validation_60x4_grid_aligned_20ev_nomct_instance,
       build_validation_60x4_grid_fullymisaligned_20ev_2mct_instance,
       build_validation_60x4_grid_fullymisaligned_20ev_1mct_instance,
       build_validation_60x4_grid_fullymisaligned_20ev_nomct_instance,
       build_validation_60x4_grid_clustered_40ev_2mct_instance,
       build_validation_60x4_grid_clustered_40ev_1mct_instance,
       build_validation_60x4_grid_clustered_40ev_nomct_instance,
       build_validation_60x4_grid_aligned_40ev_2mct_instance,
       build_validation_60x4_grid_aligned_40ev_1mct_instance,
       build_validation_60x4_grid_aligned_40ev_nomct_instance,
       build_validation_60x4_grid_fullymisaligned_40ev_2mct_instance,
       build_validation_60x4_grid_fullymisaligned_40ev_1mct_instance,
       build_validation_60x4_grid_fullymisaligned_40ev_nomct_instance

"""
60-zone x 4-level mixed-infrastructure instance on a 4 x 15 rectangular grid,
with initial EV positions clustered around zones 8 and 54.
"""
function build_validation_60x4_grid_clustered_instance(;
    theta0::Float64=1.0,
    theta1::Float64=1.0,
    theta2::Float64=1.0,
    theta3::Float64=1.0,
    theta4::Float64=1.0,
    truck_power_kw::Float64=320.0,
    truck_battery_kwh::Float64=500.0,
    truck_num_chargers::Int=2,
    num_trucks::Int=2,
    num_evs::Int=10,
    epoch_hours::Float64=1.0,
    seed::Union{Nothing,Int}=nothing,
    mu_base::Float64=46.0,
    demand_pattern::Symbol=:spread,
    arrival_rate_mode::Symbol=:legacy,
    rows::Int=15,
    cols::Int=4,
    minutes_per_km::Float64=5.0
)
    rows > 0 || error("rows must be positive")
    cols > 0 || error("cols must be positive")
    rows * cols == 60 || error("This validation instance expects rows * cols == 60")

    N = collect(1:(rows * cols))
    H = collect(1:4)

    zone_coord(j) = (div(j - 1, cols) + 1, (j - 1) % cols + 1)
    manhattan_minutes(i, j) = begin
        (ri, ci) = zone_coord(i)
        (rj, cj) = zone_coord(j)
        minutes_per_km * (abs(ri - rj) + abs(ci - cj))
    end

    fixed_zones = [14, 31, 47]
    fixed_zone_set = Set(fixed_zones)
    P = [j for j in N if !(j in fixed_zone_set)]

    num_trucks >= 0 || error("num_trucks must be nonnegative")
    K = collect(1:num_trucks)
    num_evs > 0 || error("num_evs must be positive")
    B = num_evs
    C = B

    t_zone = [manhattan_minutes(i, j) for i in N, j in N]
    tau = copy(t_zone)
    t_charge = Dict(
        (g, h) => (h - g) * 15.0
        for g in H for h in H if h > g
    )

    y = zeros(Float64, length(N), length(H))
    all_states = [(j, h) for j in N for h in H]
    cluster_centers = [8, 54]
    function zone_cluster_weight(j)
        (r, c) = zone_coord(j)
        best = minimum(begin
            (rc, cc) = zone_coord(center)
            abs(r - rc) + abs(c - cc)
        end for center in cluster_centers)
        return best == 0 ? 1.0 : best == 1 ? 0.30 : best == 2 ? 0.04 : 0.001
    end
    state_weights = [zone_cluster_weight(j) * (h == 1 ? 0.45 : h == 2 ? 0.30 : h == 3 ? 0.17 : 0.08)
                     for (j, h) in all_states]
    rng = isnothing(seed) ? RandomDevice() : MersenneTwister(seed)
    selected = Int[]
    available = collect(1:length(all_states))
    for _ in 1:min(B, length(all_states))
        total_w = sum(state_weights[i] for i in available)
        u = rand(rng) * total_w
        cum = 0.0
        pick = available[end]
        for i in available
            cum += state_weights[i]
            if cum >= u
                pick = i
                break
            end
        end
        push!(selected, pick)
        deleteat!(available, findfirst(==(pick), available))
    end
    for idx in selected
        (j, h) = all_states[idx]
        y[j, h] += 1.0
    end

    lambda_base = Array{Float64}(undef, length(N), length(H))
    demand_centers = demand_pattern == :aligned ? [8, 54] :
                     demand_pattern == :center_cluster ? [30] : Int[]
    function demand_cluster_profile(j)
        isempty(demand_centers) && return 0.0
        (r, c) = zone_coord(j)
        best = minimum(begin
            (rc, cc) = zone_coord(center)
            abs(r - rc) + abs(c - cc)
        end for center in demand_centers)
        # For the aligned/misaligned demand scenarios, use a clear two-level
        # pattern so "high" and "low" arrival zones remain consistent across tests.
        return best <= 1 ? 2.0 : -2.0
    end
    for i in N
        (r, c) = zone_coord(i)
        row_wave = sin(0.55 * r) + 0.45 * cos(0.30 * r)
        col_wave = cos(0.90 * c) + 0.35 * sin(0.45 * c)
        center_bias = exp(-0.11 * ((r - 8)^2 + (c - 2.5)^2))
        profile = if demand_pattern == :spread
            0.45 * row_wave + 0.25 * col_wave + 0.40 * center_bias
        else
            demand_cluster_profile(i)
        end

        if arrival_rate_mode == :legacy || demand_pattern == :spread
            base20 = 0.7 + 0.35 * profile
            base40 = 4.9 + 1.20 * profile
            base60 = 7.2 + 1.55 * profile
            base80 = 2.4 + 0.80 * profile

            lambda_base[i, 1] = max(0.4, round(base20; digits=1))
            lambda_base[i, 2] = max(3.2, round(base40; digits=1))
            lambda_base[i, 3] = max(5.1, round(base60; digits=1))
            lambda_base[i, 4] = max(1.8, round(base80; digits=1))
        elseif arrival_rate_mode == :zone_total_small
            # Keep a clear low/high pattern while making total zone arrival
            # intensity more realistic for the 10-EV tests.
            total_zone_rate = profile > 0 ? 2.8 : 0.9
            charge_mix = (0.06, 0.32, 0.45, 0.17)
            for h in H
                lambda_base[i, h] = round(total_zone_rate * charge_mix[h]; digits=2)
            end
        else
            error("Unsupported arrival_rate_mode=$(arrival_rate_mode). Use :legacy or :zone_total_small.")
        end
    end
    lambda_arrival = if arrival_rate_mode == :legacy || demand_pattern == :spread
        demand_scale = 10.0 / 3.5
        demand_scale .* lambda_base
    else
        lambda_base
    end

    mu = [
        mu_base * (
            (arrival_rate_mode == :legacy || demand_pattern == :spread) ? (10.0 / 3.5) : 1.0
        ) * (
                h == 4 ? 3.50 :
                h == 3 ? 3.40 :
                h == 2 ? 0.80 : 0.30
            )
        for j in N, h in H
    ]

    rho_vec = compute_rho(C; b=0.0, alfa=0.95)
    rho = zeros(Float64, length(N), length(H), C)
    for j in N, h in H, m in 1:C
        rho[j, h, m] = rho_vec[m]
    end

    jm0 = Dict{Int,Int}()
    hm0 = Dict{Int,Int}()
    m = 0
    for j in N, h in H
        cnt = Int(round(y[j, h]))
        for _ in 1:cnt
            m += 1
            jm0[m] = j
            hm0[m] = h
        end
    end

    start_zones = randperm(rng, length(P))[1:length(K)]
    jk0 = Dict(k => P[start_zones[k]] for k in K)

    l_ports = Dict(k => Float64(truck_num_chargers) for k in K)
    Dmax = truck_power_kw * epoch_hours
    E0 = Dict(k => truck_battery_kwh for k in K)
    e = Dict((g, h) => (h - g) * 10.0 for g in H for h in H if h > g)

    fixed_ports = Dict(j => 2.0 for j in fixed_zones)
    fixed_wait = Dict((j, g, h) => 10.0 for j in fixed_zones for g in H for h in H if h > g)
    M = 10_000.0

    return Instance(N, H, P, K, C, B, y, lambda_arrival, mu, rho, tau, t_zone, t_charge,
                    jm0, jk0, l_ports, Dmax, E0, e, theta0, theta1, theta2, theta3, M,
                    fixed_zones, fixed_ports, fixed_wait, theta4)
end

function build_validation_60x4_grid_clustered_2mct_instance(; kwargs...)
    inst = build_validation_60x4_grid_clustered_instance(; num_trucks=2, kwargs...)
    jk0 = Dict(1 => 29, 2 => 29)

    return Instance(inst.N, inst.H, inst.P, inst.K, inst.C, inst.B,
                    inst.y, inst.λ, inst.μ, inst.ρ, inst.τ, inst.t_zone, inst.t_charge,
                    inst.jm0, jk0, inst.l_ports, inst.Dmax, inst.E0, inst.e,
                    inst.θ0, inst.θ1, inst.θ2, inst.θ3, inst.M,
                    inst.fixed_zones, inst.fixed_ports, inst.fixed_wait, inst.θ4)
end

function build_validation_60x4_grid_clustered_1mct_instance(; kwargs...)
    inst = build_validation_60x4_grid_clustered_instance(; num_trucks=1, kwargs...)
    jk0 = Dict(1 => 29)

    return Instance(inst.N, inst.H, inst.P, inst.K, inst.C, inst.B,
                    inst.y, inst.λ, inst.μ, inst.ρ, inst.τ, inst.t_zone, inst.t_charge,
                    inst.jm0, jk0, inst.l_ports, inst.Dmax, inst.E0, inst.e,
                    inst.θ0, inst.θ1, inst.θ2, inst.θ3, inst.M,
                    inst.fixed_zones, inst.fixed_ports, inst.fixed_wait, inst.θ4)
end

build_validation_60x4_grid_clustered_nomct_instance(; kwargs...) =
    build_validation_60x4_grid_clustered_instance(; num_trucks=0, kwargs...)

build_validation_60x4_grid_aligned_instance(; kwargs...) =
    build_validation_60x4_grid_clustered_instance(; demand_pattern=:aligned, kwargs...)

function build_validation_60x4_grid_aligned_2mct_instance(; kwargs...)
    inst = build_validation_60x4_grid_aligned_instance(; num_trucks=2, kwargs...)
    jk0 = Dict(1 => 29, 2 => 29)

    return Instance(inst.N, inst.H, inst.P, inst.K, inst.C, inst.B,
                    inst.y, inst.λ, inst.μ, inst.ρ, inst.τ, inst.t_zone, inst.t_charge,
                    inst.jm0, jk0, inst.l_ports, inst.Dmax, inst.E0, inst.e,
                    inst.θ0, inst.θ1, inst.θ2, inst.θ3, inst.M,
                    inst.fixed_zones, inst.fixed_ports, inst.fixed_wait, inst.θ4)
end

function build_validation_60x4_grid_aligned_1mct_instance(; kwargs...)
    inst = build_validation_60x4_grid_aligned_instance(; num_trucks=1, kwargs...)
    jk0 = Dict(1 => 29)

    return Instance(inst.N, inst.H, inst.P, inst.K, inst.C, inst.B,
                    inst.y, inst.λ, inst.μ, inst.ρ, inst.τ, inst.t_zone, inst.t_charge,
                    inst.jm0, jk0, inst.l_ports, inst.Dmax, inst.E0, inst.e,
                    inst.θ0, inst.θ1, inst.θ2, inst.θ3, inst.M,
                    inst.fixed_zones, inst.fixed_ports, inst.fixed_wait, inst.θ4)
end

build_validation_60x4_grid_aligned_nomct_instance(; kwargs...) =
    build_validation_60x4_grid_aligned_instance(; num_trucks=0, kwargs...)

build_validation_60x4_grid_fullymisaligned_instance(; kwargs...) =
    build_validation_60x4_grid_clustered_instance(; demand_pattern=:center_cluster, kwargs...)

function build_validation_60x4_grid_fullymisaligned_2mct_instance(; kwargs...)
    inst = build_validation_60x4_grid_fullymisaligned_instance(; num_trucks=2, kwargs...)
    jk0 = Dict(1 => 29, 2 => 29)

    return Instance(inst.N, inst.H, inst.P, inst.K, inst.C, inst.B,
                    inst.y, inst.λ, inst.μ, inst.ρ, inst.τ, inst.t_zone, inst.t_charge,
                    inst.jm0, jk0, inst.l_ports, inst.Dmax, inst.E0, inst.e,
                    inst.θ0, inst.θ1, inst.θ2, inst.θ3, inst.M,
                    inst.fixed_zones, inst.fixed_ports, inst.fixed_wait, inst.θ4)
end

function build_validation_60x4_grid_fullymisaligned_1mct_instance(; kwargs...)
    inst = build_validation_60x4_grid_fullymisaligned_instance(; num_trucks=1, kwargs...)
    jk0 = Dict(1 => 29)

    return Instance(inst.N, inst.H, inst.P, inst.K, inst.C, inst.B,
                    inst.y, inst.λ, inst.μ, inst.ρ, inst.τ, inst.t_zone, inst.t_charge,
                    inst.jm0, jk0, inst.l_ports, inst.Dmax, inst.E0, inst.e,
                    inst.θ0, inst.θ1, inst.θ2, inst.θ3, inst.M,
                    inst.fixed_zones, inst.fixed_ports, inst.fixed_wait, inst.θ4)
end

build_validation_60x4_grid_fullymisaligned_nomct_instance(; kwargs...) =
    build_validation_60x4_grid_fullymisaligned_instance(; num_trucks=0, kwargs...)

build_validation_60x4_grid_clustered_20ev_2mct_instance(; kwargs...) =
    build_validation_60x4_grid_clustered_2mct_instance(; num_evs=20, kwargs...)

build_validation_60x4_grid_clustered_20ev_1mct_instance(; kwargs...) =
    build_validation_60x4_grid_clustered_1mct_instance(; num_evs=20, kwargs...)

build_validation_60x4_grid_clustered_20ev_nomct_instance(; kwargs...) =
    build_validation_60x4_grid_clustered_nomct_instance(; num_evs=20, kwargs...)

build_validation_60x4_grid_aligned_20ev_2mct_instance(; kwargs...) =
    build_validation_60x4_grid_aligned_2mct_instance(; num_evs=20, kwargs...)

build_validation_60x4_grid_aligned_20ev_1mct_instance(; kwargs...) =
    build_validation_60x4_grid_aligned_1mct_instance(; num_evs=20, kwargs...)

build_validation_60x4_grid_aligned_20ev_nomct_instance(; kwargs...) =
    build_validation_60x4_grid_aligned_nomct_instance(; num_evs=20, kwargs...)

build_validation_60x4_grid_fullymisaligned_20ev_2mct_instance(; kwargs...) =
    build_validation_60x4_grid_fullymisaligned_2mct_instance(; num_evs=20, kwargs...)

build_validation_60x4_grid_fullymisaligned_20ev_1mct_instance(; kwargs...) =
    build_validation_60x4_grid_fullymisaligned_1mct_instance(; num_evs=20, kwargs...)

build_validation_60x4_grid_fullymisaligned_20ev_nomct_instance(; kwargs...) =
    build_validation_60x4_grid_fullymisaligned_nomct_instance(; num_evs=20, kwargs...)

build_validation_60x4_grid_clustered_40ev_2mct_instance(; kwargs...) =
    build_validation_60x4_grid_clustered_2mct_instance(; num_evs=40, kwargs...)

build_validation_60x4_grid_clustered_40ev_1mct_instance(; kwargs...) =
    build_validation_60x4_grid_clustered_1mct_instance(; num_evs=40, kwargs...)

build_validation_60x4_grid_clustered_40ev_nomct_instance(; kwargs...) =
    build_validation_60x4_grid_clustered_nomct_instance(; num_evs=40, kwargs...)

build_validation_60x4_grid_aligned_40ev_2mct_instance(; kwargs...) =
    build_validation_60x4_grid_aligned_2mct_instance(; num_evs=40, kwargs...)

build_validation_60x4_grid_aligned_40ev_1mct_instance(; kwargs...) =
    build_validation_60x4_grid_aligned_1mct_instance(; num_evs=40, kwargs...)

build_validation_60x4_grid_aligned_40ev_nomct_instance(; kwargs...) =
    build_validation_60x4_grid_aligned_nomct_instance(; num_evs=40, kwargs...)

build_validation_60x4_grid_fullymisaligned_40ev_2mct_instance(; kwargs...) =
    build_validation_60x4_grid_fullymisaligned_2mct_instance(; num_evs=40, kwargs...)

build_validation_60x4_grid_fullymisaligned_40ev_1mct_instance(; kwargs...) =
    build_validation_60x4_grid_fullymisaligned_1mct_instance(; num_evs=40, kwargs...)

build_validation_60x4_grid_fullymisaligned_40ev_nomct_instance(; kwargs...) =
    build_validation_60x4_grid_fullymisaligned_nomct_instance(; num_evs=40, kwargs...)

end # module
