#pragma once

#include <httplib.h>

namespace ninfer::supervisor {

// A second supervisor must never share the same control port.
inline void configure_listen_socket(httplib::Server& server) {
    server.set_socket_options([](socket_t sock) {
#ifdef _WIN32
        httplib::set_socket_opt(sock, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, 1);
#else
        httplib::set_socket_opt(sock, SOL_SOCKET, SO_REUSEADDR, 1);
#endif
    });
}

} // namespace ninfer::supervisor
