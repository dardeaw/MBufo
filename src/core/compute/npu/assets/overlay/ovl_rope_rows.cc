// Row-looping two-halves RoPE for the element-wise overlay: a 1024-element tile holds 1024/hd heads of one token; the
// angle row (cos, sin interleaved) is shared by all of them.
#include "datamovement/rope.cc"

extern "C" {
void ovl_rope_rows(bfloat16 *in, bfloat16 *lut, bfloat16 *out, int32_t hd,
                   int32_t nrows) {
  for (int32_t r = 0; r < nrows; ++r)
    rope_two_halves(in + r * hd, lut, out + r * hd, hd);
}
}
