using Plimzi
using Test

rgb = zeros(UInt8, 2, 3, 3)
for i in 1:3
    rgb[1, i, i] = 255
end
gray = grayscale(rgb)
@test gray == UInt8[76 150 29; 0 0 0]
@test blur_gray(gray) == UInt8[67 57 46; 34 28 23]
@test_throws DimensionMismatch grayscale(zeros(UInt8, 1, 2, 4))
@test_throws ArgumentError blur_gray(zeros(UInt8, 1, 0))
