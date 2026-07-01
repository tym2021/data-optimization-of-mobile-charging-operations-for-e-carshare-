module GraphBuilder

using ..Types: GraphData

export build_graph

"""
Build node-charge graph arcs and adjacency lists.

Two arc types (consistent with the Pantelidis/TRB implementation):
1) Relocation arcs: (i,h)->(j,h) for i≠j, but only if t_zone[i,j] is finite (or <= max_t if provided).
2) Charging arcs: (j,g)->(j,h) for j in P and h>g.

t_arc:
- relocation uses t_zone[i,j]
- charging uses t_charge[(g,h)] if present, else charge_step_time*(h-g)
"""
function build_graph(N::Vector{Int}, H::Vector{Int}, P::Vector{Int},
                     t_zone::Array{Float64,2};
                     t_charge::Dict{Tuple{Int,Int},Float64}=Dict{Tuple{Int,Int},Float64}(),
                     charge_step_time::Float64=8.0,
                     max_t::Union{Nothing,Float64}=nothing)

    A = NTuple{4,Int}[]
    # Relocation arcs
    for i in N, h in H, j in N
        if i != j
            tij = t_zone[i,j]
            if isfinite(tij) && (max_t === nothing || tij <= max_t)
                push!(A, (i,h,j,h))
            end
        end
    end
    # Charging arcs
    Pset = Set(P)
    for j in N
        if j in Pset
            for g in H, h in H
                if h > g
                    push!(A, (j,g,j,h))
                end
            end
        end
    end

    Aplus  = Dict((i,g) => NTuple{4,Int}[] for i in N for g in H)
    Aminus = Dict((i,g) => NTuple{4,Int}[] for i in N for g in H)
    for a in A
        (i,g,j,h) = a
        push!(Aplus[(i,g)], a)
        push!(Aminus[(j,h)], a)
    end

    t_arc = Dict{NTuple{4,Int},Float64}()
    for a in A
        (i,g,j,h) = a
        if i == j && h > g
            t_arc[a] = get(t_charge, (g,h), (h-g)*charge_step_time)
        else
            t_arc[a] = t_zone[i,j]
        end
    end

    return GraphData(A, Aplus, Aminus, t_arc)
end

end # module
