#include "core/nf4.h"

#ifdef _WIN32
#    include <fcntl.h>
#    include <io.h>
#endif

#include <algorithm>
#include <bit>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void require(bool value) {
    if (!value) throw std::runtime_error("NF4 test failed");
}

template <class F>
void rejects(F fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid NF4 input accepted");
}

void validation() {
    using namespace ninfer;
    const auto lut = make_nf4_bf16_lut(2.0F);
    for (std::size_t k : {16, 128, 160, 7280}) {
        std::vector<std::byte> row(k / 2 + k / 16, std::byte{0xf0});
        std::fill(row.begin() + k / 2, row.end(), std::byte{0x38});
        std::vector<std::uint16_t> out(k);
        decode_nf4_row(row, lut, out);
        for (std::size_t i = 0; i < k; ++i) require(out[i] == (i % 2 ? 0x3f00 : 0xbf00));
        // Exhaustive nibble/scale pattern verifying SIMD decode_nf4_row_validated matches LUT exactly.
        for (std::size_t g = 0; g < k / 16; ++g) {
            row[k / 2 + g] = static_cast<std::byte>((g * 17 + 5) % 127);
            for (std::size_t j = 0; j < 8; ++j)
                row[g * 8 + j] = static_cast<std::byte>(((g + j) * 29 + 3) & 0xff);
        }
        std::vector<std::uint16_t> out_validated(k);
        decode_nf4_row(row, lut, out);
        decode_nf4_row_validated(row, lut, out_validated);
        require(out == out_validated);
        for (std::size_t g = 0; g < k / 16; ++g) {
            const auto scale = static_cast<std::uint8_t>(row[k / 2 + g]);
            for (std::size_t j = 0; j < 8; ++j) {
                const auto code = static_cast<std::uint8_t>(row[g * 8 + j]);
                require(out_validated[g * 16 + 2 * j] == lut.words[scale * 16 + (code & 15)]);
                require(out_validated[g * 16 + 2 * j + 1] == lut.words[scale * 16 + (code >> 4)]);
            }
        }
        std::fill(out.begin(), out.end(), 0xbeef);
        for (auto word : {0x7f, 0x80, 0xff}) {
            row.back() = std::byte(word);
            rejects([&] { decode_nf4_row(row, lut, out); });
            require(std::all_of(out.begin(), out.end(), [](auto w) { return w == 0xbeef; }));
        }
    }
    for (auto word : {0U, 0x80000000U, 0xbf800000U, 0x7f800000U, 0x7fc00000U, 1U})
        rejects([&] { (void)make_nf4_bf16_lut(std::bit_cast<float>(word)); });
    std::vector<std::uint16_t> out(160);
    std::vector<std::byte> row(90);
    rejects([&] { decode_nf4_row({}, lut, out); });
    rejects([&] { decode_nf4_row(row, lut, {}); });
    rejects([&] { decode_nf4_row(row, lut, std::span(out).first(159)); });
}
} // namespace

int main(int argc, char**) {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    try {
        if (argc == 1) {
            validation();
            return 0;
        }
        // Binary test protocol: divisor word -> success word and LUT, or zero on rejection.
        std::uint32_t divisor;
        while (std::cin.read(reinterpret_cast<char*>(&divisor), sizeof(divisor))) {
            ninfer::Nf4Bf16Lut lut;
            std::uint32_t valid = 1;
            try {
                lut = ninfer::make_nf4_bf16_lut(std::bit_cast<float>(divisor));
            } catch (const std::invalid_argument&) { valid = 0; }
            std::cout.write(reinterpret_cast<const char*>(&valid), sizeof(valid));
            if (valid)
                std::cout.write(reinterpret_cast<const char*>(lut.words.data()), sizeof(lut));
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
