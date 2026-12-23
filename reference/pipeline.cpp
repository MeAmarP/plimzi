#include <opencv2/imgproc.hpp>
#if CV_VERSION_MAJOR >= 5
#include <opencv2/geometry/2d.hpp>
#endif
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
    cv::equalizeHist(gray, filtered);
    write(filtered);
    cv::createCLAHE(2.0, {2,2})->apply(gray, filtered);
    write(filtered);
    cv::medianBlur(gray, filtered, 3);
    write(filtered);
    const auto cross = cv::getStructuringElement(cv::MORPH_CROSS, {3,3});
    for (auto operation : {cv::MORPH_OPEN, cv::MORPH_CLOSE, cv::MORPH_GRADIENT,
                           cv::MORPH_TOPHAT, cv::MORPH_BLACKHAT}) {
        cv::morphologyEx(gray, filtered, operation, cross);
        write(filtered);
    }

    // Write each numerical plane as little-endian binary64 on the Linux
    // reference runner. Include both channels for complex output.
    std::ofstream numeric("numeric.bin", std::ios::binary);
    auto plane = [&](const cv::Mat& m) {
        cv::Mat doubles;
        m.convertTo(doubles, CV_64F);
        for (int y = 0; y < m.rows; ++y)
            numeric.write(reinterpret_cast<const char*>(doubles.ptr(y)),
                          m.cols * m.channels() * sizeof(double));
    };
    cv::Laplacian(gray, filtered, CV_16S, 1, 1, 0, cv::BORDER_REPLICATE);
    plane(filtered);
    cv::Scharr(gray, filtered, CV_16S, 1, 0, 1, 0, cv::BORDER_REPLICATE);
    plane(filtered);
    cv::Mat mask;
    cv::threshold(gray, mask, 65, 255, cv::THRESH_BINARY);
    cv::distanceTransform(mask, filtered, cv::DIST_L2, cv::DIST_MASK_PRECISE);
    plane(filtered);
    cv::Mat samples;
    gray.convertTo(samples, CV_64F);
    cv::dct(samples, filtered);
    plane(filtered);
    cv::Mat padded;
    cv::copyMakeBorder(samples, padded, 0, 2, 0, 0, cv::BORDER_CONSTANT);
    cv::dft(padded, filtered, cv::DFT_COMPLEX_OUTPUT);
    plane(filtered);
    return input && expected && filters && numeric ? 0 : 1;
}
