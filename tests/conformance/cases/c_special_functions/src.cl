// OpenCL C 7.4, table 64: cbrt 2 ulp, expm1 3, log1p 2, erf, erfc, tgamma 16, hypot 4, remainder 0,
// tanpi 6, asinpi, acospi and atanpi 5, atan2pi 6.
__kernel void special(__global const float *inp, __global float *outp) {
    size_t i = get_global_id(0);
    float x = inp[i];
    float y = inp[i + 64];
    float2 pair = (float2)(x, y);
    outp[i * 16] = cbrt(x);
    outp[i * 16 + 1] = expm1(x);
    outp[i * 16 + 2] = log1p(fabs(x));
    outp[i * 16 + 3] = erf(x);
    outp[i * 16 + 4] = erfc(x);
    outp[i * 16 + 5] = lgamma(fabs(x) + 3.0f);
    outp[i * 16 + 6] = tgamma(x);
    outp[i * 16 + 7] = hypot(x, y);
    outp[i * 16 + 8] = remainder(x, y);
    outp[i * 16 + 9] = tanpi(x);
    float2 both = expm1(pair);
    outp[i * 16 + 10] = both.x;
    outp[i * 16 + 11] = both.y;
    outp[i * 16 + 12] = asinpi(x / 40.0f);
    outp[i * 16 + 13] = acospi(x / 40.0f);
    outp[i * 16 + 14] = atanpi(x);
    outp[i * 16 + 15] = atan2pi(x, y);
}
