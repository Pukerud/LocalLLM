// Experimental CPU-only GSQ image projection. Included after apply_act in
// the reviewed vision_cpu.cpp. Keep the per-row reduction order of its AVX2
// kernels but fetch, convert and broadcast each weight vector only once.
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
inline __m128 gsq_reduce4(__m256 a, __m256 b, __m256 c, __m256 d) {
    const auto halves = [](__m256 v) {
        return _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    };
    return _mm_hadd_ps(_mm_hadd_ps(halves(a), halves(b)), _mm_hadd_ps(halves(c), halves(d)));
}

inline __m128 gsq_q8_rows(const float* x, const uint8_t* w, int k) {
    __m128 sums = _mm_setzero_ps();
    for (int j = 0; j < k; j += 32, w += 34) {
        const auto unpack = [](const uint8_t* p) {
            return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p))));
        };
        const auto q0 = unpack(w+2), q1 = unpack(w+10), q2 = unpack(w+18), q3 = unpack(w+26);
        const auto block = [&](const float* r) {
            const auto even = _mm256_mul_ps(_mm256_loadu_ps(r), q0);
            const auto odd = _mm256_mul_ps(_mm256_loadu_ps(r+8), q1);
            return _mm256_add_ps(_mm256_fmadd_ps(_mm256_loadu_ps(r+16), q2, even),
                                 _mm256_fmadd_ps(_mm256_loadu_ps(r+24), q3, odd));
        };
        const float* p = x+j;
        const auto dots = gsq_reduce4(block(p), block(p+k), block(p+2*k), block(p+3*k));
        const float scale = _cvtsh_ss(static_cast<uint16_t>(w[0] | (w[1] << 8)));
        sums = _mm_fmadd_ps(dots, _mm_set1_ps(scale), sums);
    }
    return sums;
}

template<bool Half>
inline __m128 gsq_float_rows(const float* x, const uint8_t* w, int k) {
    __m256 even[4]{}, odd[4]{};
    const auto load = [w](int j) {
        if constexpr (Half) return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w+2*j)));
        else return _mm256_loadu_ps(reinterpret_cast<const float*>(w)+j);
    };
    for (int j = 0; j < k; j += 16) {
        const auto a = load(j), b = load(j+8);
        for (int r = 0; r < 4; ++r) {
            const float* p = x+r*k+j;
            even[r] = _mm256_fmadd_ps(_mm256_loadu_ps(p), a, even[r]);
            odd[r] = _mm256_fmadd_ps(_mm256_loadu_ps(p+8), b, odd[r]);
        }
    }
    return gsq_reduce4(_mm256_add_ps(even[0], odd[0]), _mm256_add_ps(even[1], odd[1]),
                       _mm256_add_ps(even[2], odd[2]), _mm256_add_ps(even[3], odd[3]));
}

static bool gsq_linear4(const MatrixView& mv, const float* bias, const float* x, float* y,
                        int rows, int k, int out, CpuAct act, bool residual, CpuTeam team) {
    if (!team.cancel || !vision_cpu_has_f16c() || rows < 4*team.size || rows%4 || k%16 ||
        (mv.type != 0 && mv.type != 1 && mv.type != 8) || (mv.type == 8 && k%32)) return false;
    const size_t stride = mv.type == 8 ? 34u*(k/32) : (mv.type == 1 ? 2u : 4u)*k;
    parallel_for(rows/4, team, [&](int begin, int end) {
        for (int tile = begin; tile < end && !team.stopped(); ++tile) {
            const float* p = x+size_t(tile)*4*k;
            float* dst = y+size_t(tile)*4*out;
            for (int o = 0; o < out; ++o) {
                const auto* w = mv.data+o*stride;
                __m128 dots = mv.type == 8 ? gsq_q8_rows(p, w, k) :
                              mv.type == 1 ? gsq_float_rows<true>(p, w, k) : gsq_float_rows<false>(p, w, k);
                float values[4];
                _mm_storeu_ps(values, _mm_add_ps(dots, _mm_set1_ps(bias[o])));
                for (int r = 0; r < 4; ++r) {
                    auto& v = dst[r*out+o];
                    if (residual) values[r] += v;
                    v = apply_act(values[r], act);
                }
            }
        }
    });
    return true;
}
#endif
