#include "image.hpp"

#include <array>
#include <cctype>
#include <cstring>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#include <stb_image.h>

namespace ovs {

static std::vector<unsigned char> base64_decode(const std::string& in) {
    static const auto table = [] {
        std::array<int, 256> t;
        t.fill(-1);
        const char* abc = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; ++i) t[static_cast<unsigned char>(abc[i])] = i;
        t['-'] = 62;  // variante URL-safe
        t['_'] = 63;
        return t;
    }();
    std::vector<unsigned char> out;
    out.reserve(in.size() * 3 / 4);
    unsigned buf = 0;
    int bits = 0;
    for (unsigned char c : in) {
        if (c == '=') break;
        if (std::isspace(c)) continue;
        int v = table[c];
        if (v < 0) throw InvalidImage("invalid base64 in image");
        buf = (buf << 6) | static_cast<unsigned>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<unsigned char>((buf >> bits) & 0xFF));
        }
    }
    return out;
}

ov::Tensor decode_image_base64(const std::string& b64) {
    std::string data = b64;
    if (data.rfind("data:", 0) == 0) {  // data URL: data:image/png;base64,....
        size_t comma = data.find(',');
        if (comma == std::string::npos) throw InvalidImage("invalid data URL in image");
        data = data.substr(comma + 1);
    }
    auto bytes = base64_decode(data);
    int w = 0, h = 0, ch = 0;
    unsigned char* px = stbi_load_from_memory(bytes.data(), static_cast<int>(bytes.size()), &w, &h, &ch, 3);
    if (!px) throw InvalidImage(std::string("failed to decode image: ") + stbi_failure_reason());
    ov::Tensor t(ov::element::u8, {1, static_cast<size_t>(h), static_cast<size_t>(w), 3});
    std::memcpy(t.data(), px, static_cast<size_t>(w) * h * 3);
    stbi_image_free(px);
    return t;
}

}  // namespace ovs
