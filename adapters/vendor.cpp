// Build exactly one provider. The CPU reference never substitutes for a vendor build.
#include <opencv2/core.hpp>
#include <charconv>
#include <iostream>
#include <stdexcept>
#include <string_view>

#if (defined(PLIMZI_CANN) + defined(PLIMZI_FASTCV) + defined(PLIMZI_CPU)) != 1
#error Choose exactly one worker backend
#endif
#if defined(PLIMZI_CANN)
#include <opencv2/cann_interface.hpp>
constexpr auto provider = "cann";
#elif defined(PLIMZI_FASTCV)
#include <opencv2/fastcv/blur.hpp>
#include <opencv2/fastcv/scale.hpp>
constexpr auto provider = "fastcv";
#else
#include <opencv2/imgproc.hpp>
constexpr auto provider = "cpu";
#endif

static int number(std::string_view text, int limit) {
    int n = 0;
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, n);
    if (result.ec != std::errc{} || result.ptr != end || n < 0 || n > limit)
        throw std::invalid_argument("invalid numeric argument");
    return n;
}

static cv::Mat read_plane(int w, int h) {
    cv::Mat image(h, w, CV_8UC1);
    for (int y = 0; y < h; ++y)
        if (!std::cin.read(image.ptr<char>(y), w))
            throw std::runtime_error("short input plane");
    return image;
}

#ifdef PLIMZI_CANN
static cv::Mat add_on_device(const cv::Mat& a, const cv::Mat& b, int index) {
    cv::Mat x, y, sum, output;
    a.convertTo(x, CV_32F);
    b.convertTo(y, CV_32F);
    cv::cann::initAcl();
    try {
        cv::cann::setDevice(index);
        try {
            cv::cann::add(x, y, sum);
        } catch (...) {
            cv::cann::resetDevice();
            throw;
        }
        cv::cann::resetDevice();
    } catch (...) {
        cv::cann::finalizeAcl();
        throw;
    }
    cv::cann::finalizeAcl();
    sum.convertTo(output, CV_8U);
    return output;
}
#endif

int main(int argc, char** argv) try {
    if (argc != 6 || std::string_view(argv[1]) != provider) return 2;
    const std::string_view op(argv[2]);
    constexpr int max_pixels = 16 * 1024 * 1024;
    const int w = number(argv[3], max_pixels), h = number(argv[4], max_pixels);
    const int index = number(argv[5], 65535);
    if (w == 0 || h == 0 || w > max_pixels / h) return 2;
    if (op != "add" && op != "blur" && op != "half") return 2;
    if (op != "add" && (w % 32 || h < 16 || h % 2)) return 2;
    const cv::Mat a = read_plane(w, h);
    const cv::Mat b = op == "add" ? read_plane(w, h) : cv::Mat();
    if (std::cin.peek() != EOF) return 2;
    cv::Mat out;
#if defined(PLIMZI_CANN)
    if (op != "add") return 2;
    out = add_on_device(a, b, index);
#elif defined(PLIMZI_FASTCV)
    if (index || op == "add") return 2;
    if (op == "half") {
        cv::fastcv::resizeDown(a, out, {w/2, h/2}, 0., 0.);
    } else {
        // Keep the undefined outer ring outside the requested rectangle.
        cv::Mat padded, blurred;
        cv::copyMakeBorder(a, padded, 1, 1, 16, 16, cv::BORDER_REPLICATE);
        cv::fastcv::gaussianBlur(padded, blurred, 3, false);
        out = blurred(cv::Rect(16, 1, w, h));
    }
#else
    if (index) return 2;
    if (op == "add") cv::add(a, b, out);
    if (op == "half") cv::resize(a, out, {w/2, h/2}, 0., 0., cv::INTER_AREA);
    if (op == "blur") cv::GaussianBlur(a, out, {3,3}, 0., 0., cv::BORDER_REPLICATE);
#endif
    const int scale = op == "half" ? 2 : 1;
    if (out.type() != CV_8UC1 || out.rows != h/scale || out.cols != w/scale) return 3;
    for (int y = 0; y < out.rows; ++y)
        if (!std::cout.write(out.ptr<char>(y), out.cols)) return 4;
    return std::cout.flush() ? 0 : 4;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
