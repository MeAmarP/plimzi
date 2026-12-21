#include <opencv2/imgproc.hpp>
#include <fstream>

int main() {
    cv::Mat rgb(6, 8, CV_8UC3);
    // Primaries and neutral grays avoid coefficient quantization differences.
    const cv::Vec3b colors[] = {{255,0,0}, {0,255,0}, {0,0,255},
                                {0,0,0}, {255,255,255}, {70,70,70}, {10,10,10}};
    for (int y = 0; y < rgb.rows; ++y)
        for (int x = 0; x < rgb.cols; ++x)
            rgb.at<cv::Vec3b>(y,x) = colors[(x + y*y) % 7];

    cv::Mat gray, blur, small;
    cv::cvtColor(rgb, gray, cv::COLOR_RGB2GRAY);
    cv::blur(gray, blur, {3,3}, {-1,-1}, cv::BORDER_REPLICATE);
    cv::resize(blur, small, {4,3}, 0, 0, cv::INTER_NEAREST);

    std::ofstream input("input.ppm", std::ios::binary);
    input << "P6\n8 6\n255\n";
    input.write(reinterpret_cast<const char*>(rgb.data), 144);
    std::ofstream expected("expected.pgm", std::ios::binary);
    expected << "P5\n4 3\n255\n";
    expected.write(reinterpret_cast<const char*>(small.data), 12);
    // Each output is contiguous Gray8, with fixed dimensions below.
    std::ofstream filters("filters.bin", std::ios::binary);
    auto write = [&](const cv::Mat& m) {
        for (int y = 0; y < m.rows; ++y)
            filters.write(reinterpret_cast<const char*>(m.ptr(y)), m.cols);
    };
    cv::Mat filtered;
    float weights[] = {-1,0,1};
    cv::Mat kernel(1,3,CV_32F,weights);
    cv::filter2D(gray, filtered, -1, kernel,
                 {-1,-1}, 0, cv::BORDER_REPLICATE);
    write(filtered);
    cv::GaussianBlur(gray, filtered, {7,7}, 1.0, 1.0, cv::BORDER_REPLICATE);
    write(filtered);
    cv::resize(gray, filtered, {11,9}, 0, 0, cv::INTER_LINEAR);
    write(filtered);
    double affine[] = {1,0,-0.5,0,1,0.25};
    cv::Mat inverse(2,3,CV_64F,affine);
    cv::warpAffine(gray, filtered, inverse, {8,6}, cv::INTER_LINEAR | cv::WARP_INVERSE_MAP,
                   cv::BORDER_CONSTANT);
    write(filtered);
    return input && expected && filters ? 0 : 1;
}
