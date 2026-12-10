#include "dashboard.hpp"

namespace ninfer::supervisor {

std::string_view dashboard_html() {
    static constexpr unsigned char bytes[] = {
#include "dashboard_bytes.inc"
    };
    return {reinterpret_cast<const char*>(bytes), sizeof(bytes)};
}

} // namespace ninfer::supervisor
