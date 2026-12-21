module Plimzi

export grayscale, blur_gray

const bridge = joinpath(@__DIR__, "..", "..", "native", "target", "release", "libplimzi_native")

function packed(op::UInt32, bytes::Vector{UInt8}, w::Int, h::Int, channels::Int)
    w > 0 && h > 0 || throw(ArgumentError("expected positive dimensions"))
    count = Base.checked_mul(w, h)
    length(bytes) == Base.checked_mul(count, channels) || throw(DimensionMismatch("packed image"))
    out = zeros(UInt8, count)
    status = ccall((:plimzi_filter_u8, bridge), Int32,
                   (UInt32, Ptr{UInt8}, Csize_t, Csize_t, Csize_t, Ptr{UInt8}, Csize_t),
                   op, bytes, length(bytes), w, h, out, count)
    status == 0 || error("native operation failed with code $status")
    return out
end

"""Convert a height × width × 3 UInt8 array to a height × width Gray8 matrix."""
function grayscale(rgb::Array{UInt8,3})
    h, w, c = size(rgb)
    c == 3 || throw(DimensionMismatch("expected three RGB channels"))
    data = vec(permutedims(rgb, (3, 2, 1)))
    return permutedims(reshape(packed(UInt32(1), data, w, h, c), w, h))
end

"""Apply a replicated-edge box blur to a Gray8 matrix."""
function blur_gray(gray::Matrix{UInt8})
    h, w = size(gray)
    data = vec(permutedims(gray))
    return permutedims(reshape(packed(UInt32(2), data, w, h, 1), w, h))
end

end
