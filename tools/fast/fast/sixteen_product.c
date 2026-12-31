// Eight independent calls in parallel. Each work item has a separate sum.
// The order within a work item and the final tree follow fully_connected.cc.
#include <immintrin.h>
#include <stdint.h>
#include <string.h>

typedef __m256 Vec;
static inline Vec half(Vec x) {
    return _mm256_cvtph_ps(_mm256_cvtps_ph(x, 0));
}

static inline float rounded(float x) {
    return _cvtsh_ss(_cvtss_sh(x, 0));
}

static void unpack(int bits, int width, const void *codes, const float *scale,
                   int separate, float *full, float *small) {
    if (bits == 32) {
        memcpy(full, codes, width * sizeof(float));
        for (int i = 0; i < width; ++i) small[i] = rounded(full[i]);
    } else if (bits == 16) {
        for (int i = 0; i < width; ++i)
            small[i] = full[i] = _cvtsh_ss(((const uint16_t *)codes)[i]);
    } else {
        const int8_t *p = codes;
        float gain = rounded(separate && *scale < 0x1p-14f && *scale > 0 ? 0x1p-14f : *scale);
        int shift = 1 << (bits - 1);
        int i = 0;
#ifdef __AVX2__
        for (; i + 8 <= width; i += 8) {
            __m128i bytes;
            if (bits == 8) {
                bytes = _mm_loadl_epi64((const __m128i *)(p+i));
            } else {
                // Interleave the low and high nibbles, then sign extend.
                int word;
                memcpy(&word, p + i/2, 4);
                __m128i v = _mm_cvtsi32_si128(word);
                bytes = _mm_unpacklo_epi8(_mm_slli_epi16(v, 4), v);
            }
            __m256i codes8 = _mm256_cvtepi8_epi32(bytes);
            if (bits == 4) codes8 = _mm256_srai_epi32(codes8, 4);
            Vec code = _mm256_cvtepi32_ps(codes8);
            _mm256_storeu_ps(full+i, code * _mm256_set1_ps(*scale));
            if (separate == 2) continue;
            Vec g = _mm256_set1_ps(gain), bias = _mm256_set1_ps(shift);
            Vec value = separate ? half((code + bias) * g) - bias * g : code * g;
            _mm256_storeu_ps(small+i, half(value));
        }
#endif
        for (; i < width; ++i) {
            int code = bits == 8 ? p[i] : (i & 1 ? p[i/2] >> 4 : (int8_t)((uint8_t)p[i/2] << 4) >> 4);
            full[i] = code * *scale;
            small[i] = separate ? rounded(rounded((code + shift) * gain) - shift * gain)
                                : rounded(code * gain);
        }
    }
}

void project(int rows, int width, int bits, int block, int lanes, int batches,
             int separate, const uint8_t *codes, const float *scale, const Vec *x, Vec *out) {
    float full[width], small[width];
    int group = block == width ? 4 : block;
    for (int row = 0; row < rows; ++row) {
        for (int start = 0; start < width; start += block) {
            unpack(bits, block, codes, scale, separate, full + start, small + start);
            codes += block * bits / 8;
            if (bits <= 8) ++scale;
        }
        for (int b = 0; b < batches; ++b) {
            Vec h[128], m[128], f = _mm256_setzero_ps();
            const Vec *a = x + b * width * 3;
            if (separate == 2) {
                // Repeat the reference arithmetic on each column's own inputs.
                Vec y = f, z = f;
                for (int j = 0; j < width; ++j) {
                    Vec w = _mm256_set1_ps(full[j]);
                    f += a[3*j] * w;
                    y += a[3*j+1] * w;
                    z += a[3*j+2] * w;
                }
                *out++ = f;
                *out++ = y;
                *out++ = z;
                continue;
            }
            memset(h, 0, lanes * sizeof(Vec));
            memset(m, 0, lanes * sizeof(Vec));
            for (int start = 0; start < width; start += group) {
                int lane = (start / group) & (lanes - 1);
                Vec sum = h[lane], wide = m[lane];
                for (int i = start; i < start + group; i += 4) {
                    Vec partial = _mm256_setzero_ps();
                    for (int j = i; j < i + 4; ++j) {
                        Vec w = _mm256_set1_ps(small[j]);
                        f += a[3*j] * _mm256_set1_ps(full[j]);
                        Vec term = w * a[3*j+1];
                        if (separate) term = half(term);
                        sum = half(sum + term);
                        partial = half(partial + half(w * a[3*j+2]));
                    }
                    wide += partial;
                }
                h[lane] = sum;
                m[lane] = wide;
            }
            for (int stride = lanes / 2; stride; stride /= 2)
                for (int i = 0; i < stride; ++i) {
                    h[i] = half(h[i] + h[i+stride]);
                    m[i] += m[i+stride];
                }
            *out++ = f;
            *out++ = h[0];
            *out++ = half(m[0]);
        }
    }
}

// The right operand of a cache product changes at each visit. Vectorize over
// its output channels so the temporary sums stay small even for a long cache.
void attention(int batches, int rows, int width, int cols, int lanes, int mixed, int fused,
               const float *x, const float *w, float *out) {
    for (int b = 0; b < batches; ++b) {
        for (int row = 0; row < rows; ++row) {
            for (int col = 0; col < cols; col += 8) {
                Vec acc[128];
                memset(acc, 0, lanes * sizeof(Vec));
                for (int i = 0; i < width; i += 4) {
                    int lane = (i / 4) & (lanes - 1);
                    Vec sum = mixed ? _mm256_setzero_ps() : acc[lane];
                    for (int j = i; j < i + 4 && j < width; ++j) {
                        Vec v = _mm256_loadu_ps(w + j*cols + col);
                        Vec term = v * _mm256_set1_ps(x[j]);
                        if (mixed || !fused) term = half(term);
                        sum = half(sum + term);
                    }
                    if (mixed) acc[lane] += sum; else acc[lane] = sum;
                }
                for (int stride = lanes / 2; stride; stride /= 2)
                    for (int i = 0; i < stride; ++i) {
                        Vec total = acc[i] + acc[i+stride];
                        if (mixed) acc[i] = total; else acc[i] = half(total);
                    }
                _mm256_storeu_ps(out + col, half(acc[0]));
            }
            x += width;
            out += cols;
        }
        w += width * cols;
    }
}
