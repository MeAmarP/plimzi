#include "mex.h"
#include "../native/plimzi.h"

/* A uint8 RGB array requests grayscale conversion. A uint8 matrix requests
 * a box blur. MATLAB owns the inputs, output and temporary allocations. */
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[]) {
    if (nrhs != 1 || nlhs != 1) {
        mexErrMsgIdAndTxt("plimzi:arity", "Expected one input and one output");
    }
    const mxArray *image = prhs[0];
    const mwSize *dims = mxGetDimensions(image);
    const mwSize rank = mxGetNumberOfDimensions(image);
    if (!mxIsUint8(image) || mxIsComplex(image) || mxIsSparse(image) ||
        mxIsEmpty(image) || !(rank == 2 || (rank == 3 && dims[2] == 3))) {
        mexErrMsgIdAndTxt("plimzi:layout", "Expected a nonempty uint8 matrix or RGB array");
    }

    const size_t h = dims[0], w = dims[1], c = rank == 3 ? 3 : 1;
    const size_t n = mxGetNumberOfElements(image);
    if (h == 0 || w == 0 || w > SIZE_MAX / h / c || w * h * c != n) {
        mexErrMsgIdAndTxt("plimzi:size", "Invalid image dimensions");
    }
    const uint8_t *input = mxGetData(image);
    uint8_t *packed = mxMalloc(n);
    uint8_t *gray = mxCalloc(w * h, 1);
    for (size_t y = 0; y < h; ++y) {
        for (size_t x = 0; x < w; ++x) {
            for (size_t k = 0; k < c; ++k) {
                packed[(y * w + x) * c + k] = input[y + h * (x + k * w)];
            }
        }
    }
    const uint32_t op = c == 3 ? PLIMZI_GRAYSCALE : PLIMZI_BLUR_GRAY;
    const int32_t status = plimzi_filter_u8(op, packed, n, w, h, gray, w * h);
    mxFree(packed);
    if (status != 0) {
        mxFree(gray);
        mexErrMsgIdAndTxt("plimzi:filter", "Native filter failed");
    }
    plhs[0] = mxCreateNumericMatrix(h, w, mxUINT8_CLASS, mxREAL);
    uint8_t *output = mxGetData(plhs[0]);
    for (size_t y = 0; y < h; ++y) {
        for (size_t x = 0; x < w; ++x) {
            output[y + h * x] = gray[y * w + x];
        }
    }
    mxFree(gray);
}
