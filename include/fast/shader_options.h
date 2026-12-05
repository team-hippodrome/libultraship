#pragma once

#include <cstdint>

namespace Fast {

// Older warm-up lists encoded the 16-bit default Prism ID with -1 << 17,
// setting every future option bit too. Only that unambiguous legacy suffix
// may be reduced; modern feature bits remain part of the shader identity.
inline uint64_t NormalizeLegacyShaderOptions(uint64_t options) {
    constexpr uint64_t legacyMask = (uint64_t(1) << 33) - 1;
    return (options & ~legacyMask) == ~legacyMask ? options & legacyMask : options;
}

} // namespace Fast
