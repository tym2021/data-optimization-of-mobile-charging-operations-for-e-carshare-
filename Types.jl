module Types

export Instance, GraphData

"""All data needed by the MILP."""
struct Instance
    # Sets
    N::Vector{Int}     # zones
    H::Vector{Int}     # charge levels
    P::Vector{Int}     # candidate charging zones for MCTs (subset of N)
    K::Vector{Int}     # trucks
    C::Int             # max servers per node-charge
    B::Int             # total idle EVs

    # Parameters
    y::Array{Float64,2}            # y[j,h] initial idle EVs at (j,h)
    λ::Array{Float64,2}            # λ[i,g] arrival rates
    μ::Array{Float64,2}            # μ[j,h] service rates
    ρ::Array{Float64,3}            # ρ[j,h,m] utilization threshold coefficients

    τ::Array{Float64,2}            # customer access time τ[i,j]
    t_zone::Array{Float64,2}       # travel time between zones t_ij
    t_charge::Dict{Tuple{Int,Int},Float64}  # charging time from g->h at same zone (optional)

    # Initial locations
    jm0::Dict{Int,Int}   # EV slot m initial zone
    jk0::Dict{Int,Int}   # truck k initial zone

    # Truck parameters
    l_ports::Dict{Int,Float64}     # ports on truck k
    Dmax::Float64                  # max deliverable energy per epoch
    E0::Dict{Int,Float64}          # initial energy on truck k
    e::Dict{Tuple{Int,Int},Float64}# energy for g->h

    # Weights & big-M
    θ0::Float64
    θ1::Float64
    θ2::Float64
    θ3::Float64
    M::Float64

    # Mixed infrastructure extension
    fixed_zones::Vector{Int}                      # zones with fixed public chargers
    fixed_ports::Dict{Int,Float64}                # effective fixed charging capacity per zone
    fixed_wait::Dict{Tuple{Int,Int,Int},Float64}  # expected wait at fixed station (j,g,h)
    θ4::Float64                                   # weight for fixed-station charging+wait term
end

"""Graph/arc structure for node-charge graph."""
struct GraphData
    A::Vector{NTuple{4,Int}}   # list of arcs (i,g,j,h)
    Aplus::Dict{Tuple{Int,Int}, Vector{NTuple{4,Int}}}
    Aminus::Dict{Tuple{Int,Int}, Vector{NTuple{4,Int}}}
    t_arc::Dict{NTuple{4,Int}, Float64}     # arc time used in objective term θ1 * sum(t_arc * W)
end

end # module
