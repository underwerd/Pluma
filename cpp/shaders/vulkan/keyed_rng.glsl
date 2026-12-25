// Exact keyed random numbers of Pluma (cpp/include/bolt/core/keyed.hpp and
// cpp/src/pathtracer/optix/device_math.cuh) in GLSL 460.
//
// All hashing is unsigned 64-bit integer arithmetic (modulo 2^64), so results are bit-for-bit
// identical to CPU bolt::keyed_uniform and the OptiX device functions. Real is float (24-bit
// mantissa): the uniform number is the top 24 bits of the hash scaled by 2^-24, exact and in [0, 1).
//
// Requires shaderInt64 (enabled by bolt::vk::VkContext). Include right after `#version 460` (or
// anywhere: glslc accepts the #extension directive below wherever it appears).

#ifndef BOLT_VK_KEYED_RNG_GLSL
#define BOLT_VK_KEYED_RNG_GLSL

#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

// The purposes of core/keyed.hpp (kept in sync with enum Purpose : std::uint64_t).
const uint64_t PURPOSE_EMITTER = 1UL;
const uint64_t PURPOSE_EMITTER_U = 2UL;
const uint64_t PURPOSE_EMITTER_V = 3UL;
const uint64_t PURPOSE_DIRECTION_U = 4UL;
const uint64_t PURPOSE_DIRECTION_V = 5UL;
const uint64_t PURPOSE_FLIGHT = 6UL;
const uint64_t PURPOSE_LOBE = 7UL;
const uint64_t PURPOSE_BRANCH = 8UL;
const uint64_t PURPOSE_PENCIL_SHIFT_A = 9UL;
const uint64_t PURPOSE_PENCIL_SHIFT_B = 10UL;
const uint64_t PURPOSE_ROULETTE = 11UL;

// Prefixed aliases for code that avoids unprefixed constants.
const uint64_t BOLT_PURPOSE_EMITTER = PURPOSE_EMITTER;
const uint64_t BOLT_PURPOSE_EMITTER_U = PURPOSE_EMITTER_U;
const uint64_t BOLT_PURPOSE_EMITTER_V = PURPOSE_EMITTER_V;
const uint64_t BOLT_PURPOSE_DIRECTION_U = PURPOSE_DIRECTION_U;
const uint64_t BOLT_PURPOSE_DIRECTION_V = PURPOSE_DIRECTION_V;
const uint64_t BOLT_PURPOSE_FLIGHT = PURPOSE_FLIGHT;
const uint64_t BOLT_PURPOSE_LOBE = PURPOSE_LOBE;
const uint64_t BOLT_PURPOSE_BRANCH = PURPOSE_BRANCH;
const uint64_t BOLT_PURPOSE_PENCIL_SHIFT_A = PURPOSE_PENCIL_SHIFT_A;
const uint64_t BOLT_PURPOSE_PENCIL_SHIFT_B = PURPOSE_PENCIL_SHIFT_B;
const uint64_t BOLT_PURPOSE_ROULETTE = PURPOSE_ROULETTE;

// The finaliser of splitmix64: a bijection on 64-bit words.
uint64_t bolt_mix64(uint64_t z) {
    z += 0x9e3779b97f4a7c15UL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9UL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebUL;
    return z ^ (z >> 31);
}

// The uniform number in [0, 1) of the key (stream, sample_id, event_id, purpose).
float bolt_keyed_uniform(uint64_t stream, uint64_t sample_id, uint64_t event_id, uint64_t purpose) {
    uint64_t h = bolt_mix64(stream);
    h = bolt_mix64(h ^ sample_id);
    h = bolt_mix64(h ^ event_id);
    h = bolt_mix64(h ^ purpose);
    return float(h >> 40) * (1.0 / 16777216.0);
}

// Shared-round keys: key_number(key_event(key_path(s, p), e), k) equals keyed_uniform(s, p, e, k)
// bit for bit.
uint64_t bolt_key_path(uint64_t stream, uint64_t sample_id) {
    return bolt_mix64(bolt_mix64(stream) ^ sample_id);
}

uint64_t bolt_key_event(uint64_t path, uint64_t event_id) {
    return bolt_mix64(path ^ event_id);
}

float bolt_key_number(uint64_t event_hash, uint64_t purpose) {
    return float(bolt_mix64(event_hash ^ purpose) >> 40) * (1.0 / 16777216.0);
}

#endif  // BOLT_VK_KEYED_RNG_GLSL
