module RhoLambda

using DelimitedFiles

export compute_rho, load_lambda_vector, lambda_vector_to_matrix

"""
Compute rho(m) by solving:
  sum_{k=0}^{m-1} ((m-k)*m!*m^b)/k! * 1/x^(m+b+1-k) = 1/(1-alfa)

This matches generate_rho.m.
We use robust bisection (no extra packages).
"""
function compute_rho(Cj::Int; b::Float64=0.0, alfa::Float64=0.95)
    rho = zeros(Float64, Cj)

    for m in 1:Cj
        m_big = BigFloat(m)
        b_big = BigFloat(b)
        target = inv(BigFloat(1.0 - alfa))
        f(x) = begin
            x_big = BigFloat(x)
            sum_temp = big(0.0)
            for k in 0:(m-1)
                num = BigFloat(m-k) * BigFloat(factorial(big(m))) * (m_big^b_big)
                den = BigFloat(factorial(big(k)))
                pow = BigFloat(m + 1 - k) + b_big
                sum_temp += (num/den) * (x_big^(-pow))
            end
            Float64(sum_temp - target)
        end

        # Find bracket [lo, hi] with f(lo)>0 and f(hi)<0
        lo = 1e-10
        hi = 1.0
        flo = f(lo)
        fhi = f(hi)
        # Increase hi until sign change
        flo_pos = !isfinite(flo) || flo > 0
        while !(flo_pos && isfinite(fhi) && fhi < 0)
            hi *= 10.0
            fhi = f(hi)
            if hi > 1e20
                error("Failed to bracket root for rho(m=$m). Try different initial bounds.")
            end
        end

        # Bisection
        for _ in 1:200
            mid = 0.5*(lo+hi)
            fm = f(mid)
            if fm > 0
                lo = mid
            else
                hi = mid
            end
            if abs(hi-lo) <= 1e-10*max(1.0, abs(mid))
                break
            end
        end
        rho[m] = 0.5*(lo+hi)
    end

    return rho
end

"""Load a lambda vector saved by MATLAB (-ascii)."""
load_lambda_vector(path::AbstractString) = vec(readdlm(path, Float64))

"""
Convert MATLAB-style node-charge vector λ (length N*H) into matrix λ[i,g]
Indexing matches EV_relo_MIP_TRB_1.m: idx = (g-1)*N + i
"""
function lambda_vector_to_matrix(lam_vec::Vector{Float64}, N::Int, H::Int)
    @assert length(lam_vec) == N*H
    λ = zeros(Float64, N, H)
    for g in 1:H, i in 1:N
        idx = (g-1)*N + i
        λ[i,g] = lam_vec[idx]
    end
    return λ
end

end # module
