module InstanceValidation50x4

using Random
using ..Types: Instance
using ..RhoLambda: compute_rho

export build_validation_50x4_instance

"""
50-zone x 4-level mixed-infrastructure instance.

- Three fixed public stations at zones 1, 25, and 50
- Fixed-station expected waiting time = 10 for all charging jumps
- Fixed-station capacity = 2
- MCV candidate zones are all non-fixed zones
- 10 EV start states are sampled randomly with a low-charge bias
- MCT start zones are sampled randomly from non-fixed zones
"""
function build_validation_50x4_instance(;
    theta0::Float64=1.0,
    theta1::Float64=1.0,
    theta2::Float64=1.0,
    theta3::Float64=1.0,
    theta4::Float64=1.0,
    truck_power_kw::Float64=320.0,
    truck_battery_kwh::Float64=500.0,
    truck_num_chargers::Int=4,
    epoch_hours::Float64=1.0,
    seed::Union{Nothing,Int}=nothing,
    mu_base::Float64=46.0
)
    N = collect(1:50)
    H = collect(1:4)

    fixed_zones = [1,25,50]
    P = [j for j in N if !(j in Set(fixed_zones))]

    K = collect(1:3)
    B = 10
    C = B

    t_zone = [abs(i-j)*5.0 for i in N, j in N]
    tau = copy(t_zone)
    t_charge = Dict(
        (g,h) => (h-g)*15.0
        for g in H for h in H if h > g
    )

    y = zeros(Float64, length(N), length(H))
    all_states = [(j,h) for j in N for h in H]
    state_weights = [h == 1 ? 0.45 : h == 2 ? 0.30 : h == 3 ? 0.17 : 0.08 for (_, h) in all_states]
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

    demand_scale = B / 3.5
    lambda_base = [
        1.1  4.8  6.9  2.4;
        2.0  3.9  5.6  3.7;
        0.9  6.1  8.4  4.1;
        1.7  5.4  9.2  1.8;
        0.8  7.0  10.1 5.0;
        1.4  8.3  6.2  2.7;
        2.6  4.5  11.0 3.3;
        1.2  5.9  7.8  4.6;
        2.3  6.7  8.9  5.4;
        0.6  7.5  9.7  2.1;
        1.5  4.2  6.5  2.8;
        2.2  5.6  7.4  3.9;
        1.0  6.8  9.1  4.4;
        1.8  5.1  10.3 2.6;
        0.7  7.4  11.2 5.2;
        1.6  8.0  6.8  3.1;
        2.4  4.9  10.7 3.6;
        1.3  6.2  8.0  4.8;
        2.1  6.9  9.4  5.6;
        0.5  7.8  10.0 2.3;
        1.7  4.6  7.1  2.9;
        2.5  5.8  8.2  4.0;
        0.8  6.5  9.5  4.7;
        1.9  5.3  10.6 2.5;
        0.9  7.2  11.4 5.1;
        1.2  4.7  6.7  2.6;
        2.1  4.1  5.9  3.5;
        1.0  6.3  8.6  4.2;
        1.8  5.6  9.4  1.9;
        0.9  7.1  10.4 5.1;
        1.5  8.4  6.4  2.9;
        2.7  4.7  11.1 3.4;
        1.3  6.0  7.9  4.5;
        2.4  6.8  9.0  5.5;
        0.7  7.6  9.9  2.2;
        1.6  4.4  6.8  2.7;
        2.3  5.7  7.6  3.8;
        1.1  6.9  9.2  4.3;
        1.9  5.2  10.4 2.7;
        0.8  7.5  11.3 5.3;
        1.7  8.1  6.9  3.2;
        2.5  5.0  10.8 3.7;
        1.4  6.3  8.1  4.9;
        2.2  7.0  9.5  5.7;
        0.6  7.9  10.1 2.4;
        1.8  4.8  7.3  3.0;
        2.6  5.9  8.4  4.1;
        0.9  6.6  9.6  4.8;
        2.0  5.5  10.7 2.6;
        1.0  7.3  11.5 5.2
    ]
    lambda_arrival = demand_scale .* lambda_base

    mu = [
        mu_base * demand_scale * (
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
    e = Dict((g,h) => (h-g)*10.0 for g in H for h in H if h > g)

    fixed_ports = Dict(j => 2.0 for j in fixed_zones)
    fixed_wait = Dict((j,g,h) => 10.0 for j in fixed_zones for g in H for h in H if h > g)
    M = 10_000.0

    return Instance(N,H,P,K,C,B, y,lambda_arrival,mu,rho, tau,t_zone,t_charge,
                    jm0,jk0, l_ports,Dmax,E0,e, theta0,theta1,theta2,theta3, M,
                    fixed_zones, fixed_ports, fixed_wait, theta4)
end

end # module
