// Row-looping RMSNorm for the element-wise overlay: a 1024-element tile holds `nrows` rows of `cols` elements.
#include "norm/rms_norm.cc"

extern "C" {
void ovl_rms_rows(bfloat16 *in, bfloat16 *out, int32_t cols, int32_t nrows,
                  float eps) {
  for (int32_t r = 0; r < nrows; ++r)
    rms_norm_eps(in + r * cols, out + r * cols, cols, eps);
}
}
