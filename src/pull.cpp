#include "pull.hpp"

#include <fcntl.h>
#include <netdb.h>
#include <openssl/err.h>
#include <openssl/evp.h>
#include <openssl/ssl.h>
#include <poll.h>
#include <sys/file.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <thread>

#include "util.hpp"
#include "version.hpp"

using json = nlohmann::json;
namespace fs = std::filesystem;
using steady = std::chrono::steady_clock;

namespace ovs {

uint64_t PullPlan::total_size() const {
    uint64_t t = 0;
    for (auto& f : files) t += f.size;
    return t;
}

namespace {

const std::string kHF = "https://huggingface.co";
const char* kMarker = ".ov-serve-pull.json";  // dentro del modelo: de donde salio (repo y commit)

class PullCancelled : public std::runtime_error {
public:
    PullCancelled() : std::runtime_error("pull cancelled") {}
};

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
    return s;
}

std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> out;
    size_t a = 0;
    for (size_t b; (b = s.find(sep, a)) != std::string::npos; a = b + 1) out.push_back(s.substr(a, b - a));
    out.push_back(s.substr(a));
    return out;
}

// ---------------------------------------------------------------------------------------------------------------
// Cliente HTTPS minimo sobre OpenSSL. No se usa el cliente de cpp-httplib porque reordena y recodifica la query
// de la URL, y las URL firmadas de la CDN de Hugging Face dejan de valer (403). Las redirecciones se siguen a
// mano: las descargas grandes van a la CDN (otro dominio, que no debe recibir el token) y las pequenas a una
// ruta relativa.

using Headers = std::vector<std::pair<std::string, std::string>>;

class NetError : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct ParsedUrl {
    std::string host, path;
    int port = 443;
};

ParsedUrl parse_url(const std::string& url) {
    if (url.rfind("https://", 0) != 0) throw NetError("unsupported URL (only https): " + url);
    size_t slash = url.find('/', 8);
    std::string hostport = url.substr(8, slash == std::string::npos ? std::string::npos : slash - 8);
    ParsedUrl u;
    u.path = slash == std::string::npos ? "/" : url.substr(slash);
    u.host = hostport;
    if (auto colon = hostport.find(':'); colon != std::string::npos) {
        u.host = hostport.substr(0, colon);
        u.port = std::atoi(hostport.c_str() + colon + 1);
    }
    return u;
}

class TlsConn {
public:
    TlsConn(const std::string& host, int port, int timeout_s) {
        addrinfo hints{};
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        addrinfo* res = nullptr;
        if (getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &res) != 0)
            throw NetError("cannot resolve " + host);
        for (auto* a = res; a && fd_ < 0; a = a->ai_next) {
            int fd = ::socket(a->ai_family, a->ai_socktype | SOCK_CLOEXEC | SOCK_NONBLOCK, a->ai_protocol);
            if (fd < 0) continue;
            int rc = ::connect(fd, a->ai_addr, a->ai_addrlen);
            if (rc != 0 && errno == EINPROGRESS) {
                pollfd p{fd, POLLOUT, 0};
                int err = 0;
                socklen_t len = sizeof(err);
                if (::poll(&p, 1, 30000) == 1 && getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &len) == 0 && err == 0)
                    rc = 0;
            }
            if (rc != 0) {
                ::close(fd);
                continue;
            }
            ::fcntl(fd, F_SETFL, ::fcntl(fd, F_GETFL) & ~O_NONBLOCK);
            timeval tv{timeout_s, 0};
            setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
            setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
            fd_ = fd;
        }
        freeaddrinfo(res);
        if (fd_ < 0) throw NetError("cannot connect to " + host);
        ssl_ = SSL_new(ctx());
        SSL_set_fd(ssl_, fd_);
        SSL_set_tlsext_host_name(ssl_, host.c_str());
        SSL_set1_host(ssl_, host.c_str());  // el certificado tiene que ser de ese host
        if (SSL_connect(ssl_) != 1) {
            char err[256];
            ERR_error_string_n(ERR_get_error(), err, sizeof(err));
            throw NetError("TLS connection to " + host + " failed: " + err);
        }
    }
    ~TlsConn() {
        if (ssl_) SSL_free(ssl_);
        if (fd_ >= 0) ::close(fd_);
    }
    TlsConn(const TlsConn&) = delete;
    TlsConn& operator=(const TlsConn&) = delete;

    void write_all(const std::string& s) {
        for (size_t off = 0; off < s.size();) {
            int n = SSL_write(ssl_, s.data() + off, static_cast<int>(s.size() - off));
            if (n <= 0) throw NetError("connection lost while sending");
            off += static_cast<size_t>(n);
        }
    }
    // Bytes leidos; 0 = el servidor cerro la conexion. NetError si vence el tiempo de espera o se corta.
    size_t read(char* buf, size_t cap) {
        errno = 0;
        int n = SSL_read(ssl_, buf, static_cast<int>(cap));
        if (n > 0) return static_cast<size_t>(n);
        if (SSL_get_error(ssl_, n) == SSL_ERROR_ZERO_RETURN) return 0;
        throw NetError(errno == EAGAIN || errno == EWOULDBLOCK ? "timed out" : "connection lost");
    }

private:
    static SSL_CTX* ctx() {
        static SSL_CTX* c = [] {
            SSL_CTX* c = SSL_CTX_new(TLS_client_method());
            SSL_CTX_set_default_verify_paths(c);  // certificados del sistema
            SSL_CTX_set_verify(c, SSL_VERIFY_PEER, nullptr);
            SSL_CTX_set_min_proto_version(c, TLS1_2_VERSION);
            SSL_CTX_set_options(c, SSL_OP_IGNORE_UNEXPECTED_EOF);  // cierre sin close_notify = fin del cuerpo
            return c;
        }();
        return c;
    }
    int fd_ = -1;
    SSL* ssl_ = nullptr;
};

// Decodificador de Transfer-Encoding: chunked en streaming.
class Unchunker {
public:
    bool done() const { return done_; }
    // Devuelve false si sink cancela.
    bool feed(const char* d, size_t n, const std::function<bool(const char*, size_t)>& sink) {
        buf_.append(d, n);
        size_t p = 0;
        while (!done_) {
            if (left_ > 0) {
                size_t take = std::min<uint64_t>(left_, buf_.size() - p);
                if (take == 0) break;
                if (!sink(buf_.data() + p, take)) return false;
                p += take;
                left_ -= take;
                crlf_ = left_ == 0;
                continue;
            }
            if (crlf_) {
                if (buf_.size() - p < 2) break;
                p += 2;
                crlf_ = false;
                continue;
            }
            size_t eol = buf_.find("\r\n", p);
            if (eol == std::string::npos) break;
            left_ = std::strtoull(buf_.substr(p, eol - p).c_str(), nullptr, 16);
            p = eol + 2;
            if (left_ == 0) done_ = true;
        }
        buf_.erase(0, p);
        return true;
    }

private:
    std::string buf_;
    uint64_t left_ = 0;
    bool crlf_ = false, done_ = false;
};

Headers headers_for(const std::string& host) {
    Headers h{{"User-Agent", std::string("ov-serve/") + OVS_VERSION}};
    if (host == "huggingface.co")
        if (const char* t = std::getenv("HF_TOKEN"); t && *t) h.emplace_back("Authorization", std::string("Bearer ") + t);
    return h;
}

struct GetResult {
    int status = 0;
    bool cancelled = false;  // on_data devolvio false
    std::string error;       // fallo de red (conexion, corte a mitad): se puede reintentar
};

GetResult http_get(std::string url, const Headers& extra, const std::function<bool(int)>& on_status,
                   const std::function<bool(const char*, size_t)>& on_data, int read_timeout_s = 60) {
    for (int hop = 0; hop < 8; ++hop) {
        int status = 0;
        try {
            const ParsedUrl u = parse_url(url);
            TlsConn conn(u.host, u.port, read_timeout_s);
            std::string req = "GET " + u.path + " HTTP/1.1\r\nHost: " + u.host + "\r\n";
            for (auto& [k, v] : headers_for(u.host)) req += k + ": " + v + "\r\n";
            for (auto& [k, v] : extra) req += k + ": " + v + "\r\n";
            req += "Accept: */*\r\nAccept-Encoding: identity\r\nConnection: close\r\n\r\n";
            conn.write_all(req);

            std::string buf;
            std::vector<char> tmp(1 << 16);
            size_t end;
            while ((end = buf.find("\r\n\r\n")) == std::string::npos) {
                size_t n = conn.read(tmp.data(), tmp.size());
                if (n == 0) throw NetError("connection closed before the response");
                buf.append(tmp.data(), n);
                if (buf.size() > (1 << 20)) throw NetError("response headers too large");
            }
            const std::string head = buf.substr(0, end);
            std::string body = buf.substr(end + 4);
            if (head.size() < 12 || head.rfind("HTTP/1.", 0) != 0) throw NetError("invalid HTTP response");
            status = std::atoi(head.c_str() + 9);
            std::map<std::string, std::string> h;
            for (auto& line : split(head, '\n')) {
                auto colon = line.find(':');
                if (colon == std::string::npos) continue;
                std::string v = line.substr(colon + 1);
                while (!v.empty() && (v.back() == '\r' || v.back() == ' ')) v.pop_back();
                while (!v.empty() && v.front() == ' ') v.erase(0, 1);
                h[lower(line.substr(0, colon))] = v;
            }
            if (status >= 300 && status < 400 && h.count("location")) {
                const std::string& loc = h["location"];
                url = loc[0] == '/' ? "https://" + u.host + (u.port == 443 ? "" : ":" + std::to_string(u.port)) + loc
                                    : loc;
                continue;
            }
            if (!on_status(status)) return {status, false, {}};

            bool cancelled = false;
            auto sink = [&](const char* d, size_t n) {
                if (!on_data(d, n)) cancelled = true;
                return !cancelled;
            };
            if (lower(h["transfer-encoding"]).find("chunked") != std::string::npos) {
                Unchunker un;
                bool ok = un.feed(body.data(), body.size(), sink);
                while (ok && !un.done()) {
                    size_t n = conn.read(tmp.data(), tmp.size());
                    if (n == 0) throw NetError("connection lost");
                    ok = un.feed(tmp.data(), n, sink);
                }
            } else if (h.count("content-length")) {
                uint64_t left = std::strtoull(h["content-length"].c_str(), nullptr, 10);
                size_t first = std::min<uint64_t>(left, body.size());
                bool ok = first == 0 || sink(body.data(), first);
                left -= first;
                while (ok && left > 0) {
                    size_t n = conn.read(tmp.data(), std::min<uint64_t>(tmp.size(), left));
                    if (n == 0) throw NetError("connection lost");
                    ok = sink(tmp.data(), n);
                    left -= n;
                }
            } else {  // hasta que se cierre la conexion
                bool ok = body.empty() || sink(body.data(), body.size());
                for (size_t n; ok && (n = conn.read(tmp.data(), tmp.size())) > 0;) ok = sink(tmp.data(), n);
            }
            return {status, cancelled, {}};
        } catch (const NetError& e) {
            return {status, false, e.what()};
        }
    }
    return {0, false, "too many redirects"};
}

[[noreturn]] void fail_status(int status, const std::string& what) {
    // Hugging Face responde 401 tanto a un repo inexistente como a uno privado sin token.
    if (status == 401 || status == 404)
        throw PullError(404, what + ": not found on huggingface.co (if it is private or gated, set HF_TOKEN)");
    if (status == 403) throw PullError(403, what + ": access denied (gated repo? accept its terms and set HF_TOKEN)");
    throw PullError(502, what + ": huggingface.co answered HTTP " + std::to_string(status));
}

json get_json(const std::string& url, const std::string& what, int attempts = 3, int read_timeout_s = 60) {
    std::string body;
    GetResult r;
    for (int attempt = 0; attempt < attempts; ++attempt) {
        body.clear();
        r = http_get(url, {}, [](int s) { return s == 200; }, [&](const char* d, size_t n) {
            body.append(d, n);
            return true;
        }, read_timeout_s);
        if (r.error.empty() || attempt + 1 == attempts) break;
        std::this_thread::sleep_for(std::chrono::seconds(1 + attempt));
    }
    if (!r.error.empty()) throw PullError(502, what + ": " + r.error);
    if (r.status != 200) fail_status(r.status, what);
    auto j = json::parse(body, nullptr, false);
    if (j.is_discarded()) throw PullError(502, what + ": invalid JSON from huggingface.co");
    return j;
}

std::string url_path(const std::string& s) {
    std::string out;
    for (unsigned char c : s) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~' || c == '/') {
            out += static_cast<char>(c);
        } else {
            char buf[4];
            std::snprintf(buf, sizeof(buf), "%%%02X", c);
            out += buf;
        }
    }
    return out;
}

// ---------------------------------------------------------------------------------------------------------------
// Resolucion de nombres

fs::path repos_cache_file() {
    const char* xdg = std::getenv("XDG_CACHE_HOME");
    fs::path base = xdg && *xdg ? fs::path(xdg) : fs::path(expand_home("~/.cache"));
    return base / "ov-serve" / "openvino-repos.json";
}

// Lista de repos de huggingface.co/OpenVINO (unos 450). Se guarda en ~/.cache/ov-serve: con menos de un dia se usa
// sin red, y si el listado de Hugging Face falla (a veces da 500 tras 30 s; aqui se espera poco) se usa aunque
// sea mas antigua.
// Vacia si no hay ni listado ni cache: entonces se prueban nombres probables (ver guess_openvino).
std::vector<std::string> openvino_repos() {
    static std::mutex mtx;
    std::lock_guard g(mtx);
    const fs::path cache = repos_cache_file();
    std::error_code ec;
    auto read_cache = [&]() -> std::vector<std::string> {
        std::ifstream f(cache);
        auto j = f ? json::parse(f, nullptr, false) : json();
        std::vector<std::string> ids;
        if (j.is_array())
            for (auto& x : j)
                if (x.is_string()) ids.push_back(x);
        return ids;
    };
    if (fs::exists(cache, ec)) {
        auto age = fs::file_time_type::clock::now() - fs::last_write_time(cache, ec);
        if (!ec && age < std::chrono::hours(24))
            if (auto ids = read_cache(); !ids.empty()) return ids;
    }
    try {
        auto j = get_json(kHF + "/api/models?author=OpenVINO&limit=1000", "listing huggingface.co/OpenVINO", 1, 8);
        std::vector<std::string> ids;
        for (auto& m : j)
            if (m.is_object() && m.contains("id") && m["id"].is_string()) ids.push_back(m["id"]);
        if (!ids.empty()) {
            fs::create_directories(cache.parent_path(), ec);
            std::ofstream(cache) << json(ids).dump() << "\n";
            return ids;
        }
    } catch (const PullError& e) {
        std::cerr << "[pull] " << e.what() << "\n";
    }
    return read_cache();
}

// Tamano estilo Ollama/HF: 7b, 0.6b, 1.5b, 135m, e4b.
bool is_size(const std::string& t) {
    if (t.size() < 2 || (t.back() != 'b' && t.back() != 'm')) return false;
    size_t i = t[0] == 'e' ? 1 : 0;
    bool digit = false, dot = false;
    for (size_t k = i; k + 1 < t.size(); ++k) {
        if (std::isdigit(static_cast<unsigned char>(t[k]))) digit = true;
        else if (t[k] == '.' && !dot) dot = true;
        else return false;
    }
    return digit;
}

const std::set<std::string>& quant_tokens() {
    static const std::set<std::string> q = {"int4", "int8", "fp16", "nf4", "fp8", "fp32"};
    return q;
}

// Cuantizacion pedida en el tag; admite tambien las de Ollama (q4_K_M -> int4, q8_0 -> int8, f16 -> fp16).
std::string tag_quant(const std::string& t) {
    if (quant_tokens().count(t)) return t;
    if (t == "f16") return "fp16";
    if (t.rfind("q4", 0) == 0) return "int4";
    if (t.rfind("q8", 0) == 0) return "int8";
    return {};
}

bool instruct_token(const std::string& t) { return t == "instruct" || t == "it" || t == "chat"; }

double size_value(const std::string& s) {  // para ordenar tamanos: "135m" < "0.6b" < "8b"
    std::string n = s.substr(s[0] == 'e' ? 1 : 0, s.size() - (s[0] == 'e' ? 2 : 1));
    double v = std::atof(n.c_str());
    return s.back() == 'm' ? v / 1000 : v;
}

// Sin listado: se prueban nombres probables con /api/models/OpenVINO/<nombre> (Hugging Face redirige las
// minusculas al nombre real). La familia se prueba tal cual y con guion entre letras y cifras (phi4 -> phi-4).
std::string guess_openvino(const std::string& family, const std::string& size, const std::string& quant,
                           const std::vector<std::string>& variants) {
    std::vector<std::string> fams = {family};
    std::string hyph;
    for (size_t i = 0; i < family.size(); ++i) {
        if (i > 0 && std::isdigit(static_cast<unsigned char>(family[i])) &&
            std::isalpha(static_cast<unsigned char>(family[i - 1])))
            hyph += '-';
        hyph += family[i];
    }
    if (hyph != family) fams.push_back(hyph);
    // Familias de Ollama cuyo nombre en Hugging Face es otro (con el listado se encuentran sin esto).
    static const std::map<std::string, std::string> aliases = {{"deepseek-r1", "deepseek-r1-distill-qwen"}};
    if (auto it = aliases.find(family); it != aliases.end()) fams.insert(fams.begin(), it->second);
    std::string var;
    for (auto& v : variants)
        if (v != "base") var += "-" + v;
    const bool base = std::find(variants.begin(), variants.end(), "base") != variants.end();
    for (auto& f : fams) {
        std::string stem = f + (size.empty() ? "" : "-" + size) + var;
        std::vector<std::string> guesses;
        if (!base) guesses.push_back(stem + "-instruct-" + quant + "-ov");
        guesses.push_back(stem + "-" + quant + "-ov");
        if (!base) guesses.push_back(stem + "-it-" + quant + "-ov");
        for (auto& g : guesses) {
            try {
                auto j = get_json(kHF + "/api/models/OpenVINO/" + g, "hf.co/OpenVINO/" + g, 1);
                if (auto id = j.value("id", ""); !id.empty()) return id;
            } catch (const PullError& e) {
                if (e.status != 404) throw;
            }
        }
    }
    return {};
}

// familia[:tag] de Ollama -> repo de OpenVINO. Cada repo se parte en tokens (Qwen2.5-Coder-7B-Instruct-int4-ov):
// la familia tiene que coincidir con los primeros (sin guiones: phi4-mini = Phi-4-mini), el tamano y las variantes
// del tag tienen que estar, la cuantizacion tiene que ser la pedida, y entre los que cumplen gana el que menos
// tokens de mas tiene (Qwen3-8B frente a Qwen3-VL-8B-Instruct). "instruct"/"it" no cuentan como de mas: en Ollama
// la version por defecto es la instruct.
std::string resolve_openvino(const std::string& family, const std::string& tag, const std::string& shown) {
    std::string size, quant;
    std::vector<std::string> variants;
    if (!tag.empty() && tag != "latest")
        for (auto& t : split(tag, '-')) {
            if (t.empty()) continue;
            if (is_size(t) && size.empty()) size = t;
            else if (auto q = tag_quant(t); !q.empty() && quant.empty()) quant = q;
            else variants.push_back(t);
        }
    if (quant.empty()) quant = "int4";
    const bool base = std::find(variants.begin(), variants.end(), "base") != variants.end();
    std::string fam;
    for (char c : family)
        if (c != '-') fam += c;

    struct Cand {
        std::string id, size;
        double cost;
        bool instruct;
    };
    const auto repos = openvino_repos();
    if (repos.empty()) {
        if (auto id = guess_openvino(family, size, quant, variants); !id.empty()) return id;
        throw PullError(502, "the huggingface.co/OpenVINO model list is unavailable right now and no likely repo name "
                             "matched '" + shown + "'" + (size.empty() ? " (add a size, e.g. " + family + ":8b)" : "") +
                             ". Pull it by its exact name: hf.co/OpenVINO/<repo>");
    }
    std::vector<Cand> cands;
    std::vector<std::string> same_family;
    for (const auto& id : repos) {
        auto tok = split(lower(id.substr(id.find('/') + 1)), '-');
        if (tok.size() < 3 || tok.back() != "ov") continue;
        size_t qi = 0;
        while (qi < tok.size() && !quant_tokens().count(tok[qi])) ++qi;
        if (qi >= tok.size() - 1) continue;
        // Familia: concatenacion de los primeros tokens.
        std::string acc;
        size_t k = 0;
        bool match = false;
        for (; k < qi; ++k) {
            acc += tok[k];
            if (acc == fam) {
                match = true;
                break;
            }
            if (acc.size() >= fam.size()) break;
        }
        if (!match) continue;
        same_family.push_back(id);
        std::vector<std::string> rest(tok.begin() + k + 1, tok.begin() + qi);
        if (tok[qi] != quant) continue;
        if (!size.empty() && std::find(rest.begin(), rest.end(), size) == rest.end()) continue;
        bool ok = true;
        for (auto& v : variants) {
            if (v == "base") ok &= std::none_of(rest.begin(), rest.end(), instruct_token);
            else ok &= std::find(rest.begin(), rest.end(), v) != rest.end();
        }
        if (!ok) continue;
        Cand c{id, "", 0.5 * double(tok.size() - 2 - qi), false};  // sufijos tras la cuantizacion (-cw, -gq)
        for (auto& t : rest) {
            if (is_size(t) && c.size.empty()) c.size = t;
            else if (std::find(variants.begin(), variants.end(), t) != variants.end()) continue;
            else if (instruct_token(t)) c.instruct = true;
            else c.cost += 1;
        }
        cands.push_back(c);
    }
    if (cands.empty()) {
        if (same_family.empty())
            throw PullError(404, "no OpenVINO IR for '" + shown + "' in huggingface.co/OpenVINO. Pull another repo with "
                                 "hf.co/<org>/<repo>, or convert the model with scripts/convert.sh");
        std::string list;
        for (size_t i = 0; i < same_family.size() && i < 15; ++i) list += "\n  hf.co/" + same_family[i];
        if (same_family.size() > 15) list += "\n  ...";
        throw PullError(404, "no " + quant + " OpenVINO IR matches '" + shown + "'. Repos of '" + family +
                                 "' in huggingface.co/OpenVINO:" + list +
                                 "\nUse a size/variant/quantization from these (e.g. " + family +
                                 ":<size>-int8) or pull one of them by its hf.co/... name");
    }
    std::stable_sort(cands.begin(), cands.end(), [&](const Cand& a, const Cand& b) {
        if (a.cost != b.cost) return a.cost < b.cost;
        if (!base && a.instruct != b.instruct) return a.instruct;
        return a.id.size() < b.id.size();
    });
    if (size.empty()) {  // sin tamano: solo vale si no hay varios tamanos igual de buenos
        std::vector<std::string> sizes;
        for (auto& c : cands)
            if (c.cost == cands[0].cost && !c.size.empty() &&
                std::find(sizes.begin(), sizes.end(), c.size) == sizes.end())
                sizes.push_back(c.size);
        if (sizes.size() > 1) {
            std::sort(sizes.begin(), sizes.end(),
                      [](const std::string& a, const std::string& b) { return size_value(a) < size_value(b); });
            std::string list;
            for (auto& s : sizes) list += (list.empty() ? "" : ", ") + s;
            throw PullError(400, "'" + family + "' comes in several sizes (" + list + "): pick one, e.g. " + family +
                                     ":" + sizes[sizes.size() / 2]);
        }
    }
    return cands[0].id;
}

// Archivos que no hacen falta para servir el IR (documentacion y pesos en otros formatos).
bool skip_file(const std::string& name) {
    std::string n = lower(name);
    auto ends = [&](const char* suf) {
        std::string s = suf;
        return n.size() >= s.size() && n.compare(n.size() - s.size(), s.size(), s) == 0;
    };
    if (n == ".gitattributes" || ends(".md") || ends(".png") || ends(".jpg") || ends(".jpeg") || ends(".gif"))
        return true;
    for (const char* suf : {".safetensors", ".gguf", ".onnx", ".onnx_data", ".pt", ".pth", ".h5", ".msgpack", ".ckpt"})
        if (ends(suf)) return true;
    std::string base = n.substr(n.rfind('/') == std::string::npos ? 0 : n.rfind('/') + 1);
    return base.rfind("pytorch_model", 0) == 0;
}

bool safe_relative(const std::string& p) {
    if (p.empty() || p[0] == '/') return false;
    for (auto& part : split(p, '/'))
        if (part.empty() || part == "." || part == "..") return false;
    return true;
}

bool valid_ollama_part(const std::string& s) {
    return !s.empty() && std::all_of(s.begin(), s.end(), [](unsigned char c) {
        return std::isalnum(c) || c == '.' || c == '-' || c == '_';
    });
}

// ---------------------------------------------------------------------------------------------------------------
// Descarga

class Hasher {
public:
    explicit Hasher(const EVP_MD* md) : ctx_(EVP_MD_CTX_new()), md_(md) {}
    ~Hasher() { EVP_MD_CTX_free(ctx_); }
    Hasher(const Hasher&) = delete;
    Hasher& operator=(const Hasher&) = delete;
    void reset() { EVP_DigestInit_ex(ctx_, md_, nullptr); }
    void update(const void* d, size_t n) { EVP_DigestUpdate(ctx_, d, n); }
    std::string hex() {
        unsigned char out[EVP_MAX_MD_SIZE];
        unsigned len = 0;
        EVP_DigestFinal_ex(ctx_, out, &len);
        static const char* x = "0123456789abcdef";
        std::string s;
        for (unsigned i = 0; i < len; ++i) {
            s += x[out[i] >> 4];
            s += x[out[i] & 15];
        }
        return s;
    }

private:
    EVP_MD_CTX* ctx_;
    const EVP_MD* md_;
};

// Descarga (o completa) un archivo y verifica su hash: sha256 en los LFS, sha1 de blob de git en el resto.
// on_bytes recibe la variacion de bytes descargados (negativa si hay que empezar de nuevo); false cancela.
void download_file(const PullPlan& plan, const PullFile& f, const fs::path& dest,
                   const std::function<bool(int64_t)>& on_bytes) {
    const bool lfs = !f.sha256.empty();
    Hasher h(lfs ? EVP_sha256() : EVP_sha1());
    auto start_hash = [&] {
        h.reset();
        if (!lfs) {  // git hashea "blob <tamano>\0" + contenido
            std::string hdr = "blob " + std::to_string(f.size);
            h.update(hdr.c_str(), hdr.size() + 1);
        }
    };
    const std::string url = kHF + "/" + plan.repo + "/resolve/" + plan.revision + "/" + url_path(f.name);
    std::error_code ec;
    fs::create_directories(dest.parent_path());

    for (int pass = 0;; ++pass) {
        uint64_t have = fs::exists(dest, ec) ? fs::file_size(dest, ec) : 0;
        if (have > f.size) {
            fs::remove(dest, ec);
            have = 0;
        }
        start_hash();
        if (have > 0) {  // lo que ya estaba en disco de una descarga anterior entra en el hash
            std::ifstream in(dest, std::ios::binary);
            std::vector<char> buf(1 << 20);
            for (uint64_t left = have; left > 0 && in;) {
                in.read(buf.data(), static_cast<std::streamsize>(std::min<uint64_t>(buf.size(), left)));
                auto n = in.gcount();
                if (n <= 0) break;
                h.update(buf.data(), static_cast<size_t>(n));
                left -= static_cast<uint64_t>(n);
            }
            if (!on_bytes(static_cast<int64_t>(have))) throw PullCancelled();
        }
        if (f.size == 0) std::ofstream(dest, std::ios::binary | std::ios::app);
        uint64_t downloaded = 0;
        for (int attempt = 0; have < f.size; ++attempt) {
            std::ofstream out(dest, std::ios::binary | std::ios::app);
            if (!out) throw PullError(500, "cannot write " + dest.string());
            Headers range;
            if (have > 0) range.emplace_back("Range", "bytes=" + std::to_string(have) + "-");
            bool write_error = false;
            auto r = http_get(
                url, range,
                [&](int status) {
                    if (status == 200 && have > 0) {  // el servidor ignoro el Range: se empieza de cero
                        out.close();
                        out.open(dest, std::ios::binary | std::ios::trunc);
                        on_bytes(-static_cast<int64_t>(have));
                        have = 0;
                        start_hash();
                    }
                    return status == 200 || status == 206;
                },
                [&](const char* d, size_t n) {
                    out.write(d, static_cast<std::streamsize>(n));
                    if (!out) {
                        write_error = true;
                        return false;
                    }
                    h.update(d, n);
                    have += n;
                    downloaded += n;
                    return on_bytes(static_cast<int64_t>(n));
                });
            out.close();
            if (write_error) throw PullError(500, "cannot write " + dest.string() + " (disk full?)");
            if (r.cancelled) throw PullCancelled();
            if (have >= f.size) break;
            if (r.error.empty() && r.status != 200 && r.status != 206) fail_status(r.status, f.name);
            if (attempt >= 5)
                throw PullError(502, f.name + ": " + (r.error.empty() ? std::string("incomplete download") : r.error));
            std::this_thread::sleep_for(std::chrono::seconds(2 * (attempt + 1)));
        }
        if (have == f.size && h.hex() == (lfs ? f.sha256 : f.git_sha1)) return;
        fs::remove(dest, ec);
        on_bytes(-static_cast<int64_t>(have));
        // Un archivo que ya estaba completo pero corrupto se vuelve a bajar una vez; si lo recien bajado no
        // cuadra, es un error.
        if (pass > 0 || downloaded > 0)
            throw PullError(502, f.name + ": checksum mismatch (corrupted download; run the pull again)");
    }
}

// Cerrojo entre procesos (CLI y servidor) y entre hilos: una sola descarga de cada modelo a la vez. Al soltarlo
// se borra el archivo si no queda una descarga a medias que reanudar.
class PullLock {
public:
    PullLock(const fs::path& lockfile, fs::path work) : path_(lockfile), work_(std::move(work)) {
        fs::create_directories(lockfile.parent_path());
        fd_ = ::open(lockfile.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0644);
        if (fd_ < 0) throw PullError(500, "cannot create " + lockfile.string());
        if (::flock(fd_, LOCK_EX | LOCK_NB) != 0) {
            ::close(fd_);
            throw PullError(409, "this model is already being pulled");
        }
    }
    ~PullLock() {
        std::error_code ec;
        if (!fs::exists(work_, ec)) fs::remove(path_, ec);
        ::close(fd_);
    }
    PullLock(const PullLock&) = delete;
    PullLock& operator=(const PullLock&) = delete;

private:
    fs::path path_, work_;
    int fd_ = -1;
};

std::optional<json> read_marker(const fs::path& dir) {
    std::ifstream f(dir / kMarker);
    if (!f) return std::nullopt;
    auto j = json::parse(f, nullptr, false);
    if (j.is_discarded() || !j.is_object()) return std::nullopt;
    return j;
}

}  // namespace

PullPlan resolve_pull(const std::string& raw) {
    std::string name = raw;
    while (!name.empty() && std::isspace(static_cast<unsigned char>(name.back()))) name.pop_back();
    while (!name.empty() && std::isspace(static_cast<unsigned char>(name.front()))) name.erase(0, 1);
    if (name.empty()) throw PullError(400, "model is required");

    PullPlan plan;
    std::string lname = lower(name);
    std::string hf_rest;
    for (const char* prefix : {"https://huggingface.co/", "huggingface.co/", "hf.co/"})
        if (lname.rfind(prefix, 0) == 0) {
            hf_rest = name.substr(std::string(prefix).size());
            break;
        }
    if (!hf_rest.empty()) {
        if (auto colon = hf_rest.rfind(':'); colon != std::string::npos) {
            if (lower(hf_rest.substr(colon + 1)) != "latest")
                throw PullError(400, "tags are not supported for hf.co models (the repo is the whole model): use hf.co/" +
                                         hf_rest.substr(0, colon));
            hf_rest = hf_rest.substr(0, colon);
        }
        auto parts = split(hf_rest, '/');
        if (parts.size() != 2 || !valid_ollama_part(parts[0]) || !valid_ollama_part(parts[1]))
            throw PullError(400, "invalid model name '" + name + "': expected hf.co/<org>/<repo>");
        plan.repo = hf_rest;
        plan.dir = "hf.co/" + hf_rest;
        plan.name = plan.dir + ":latest";
    } else {
        auto colon = lname.find(':');
        std::string family = lname.substr(0, colon);
        std::string tag = colon == std::string::npos ? "" : lname.substr(colon + 1);
        if (family.find('/') != std::string::npos || !valid_ollama_part(family) ||
            (colon != std::string::npos && !valid_ollama_part(tag)))
            throw PullError(400, "invalid model name '" + name +
                                     "': use an Ollama library name (qwen3:8b) or hf.co/<org>/<repo>");
        plan.repo = resolve_openvino(family, tag, name);
        plan.dir = tag.empty() ? family : family + ":" + tag;
        plan.name = family + ":" + (tag.empty() ? "latest" : tag);
    }

    auto info = get_json(kHF + "/api/models/" + plan.repo + "?blobs=true", "hf.co/" + plan.repo);
    plan.revision = info.value("sha", "");
    if (plan.revision.empty()) throw PullError(502, "hf.co/" + plan.repo + ": no revision in the repo metadata");
    bool has_ir = false;
    for (auto& s : info.value("siblings", json::array())) {
        if (!s.is_object() || !s.contains("rfilename")) continue;
        PullFile f;
        f.name = s["rfilename"].get<std::string>();
        if (skip_file(f.name)) continue;
        if (!safe_relative(f.name)) throw PullError(502, "hf.co/" + plan.repo + ": unsafe file name " + f.name);
        f.size = s.value("size", uint64_t{0});
        if (auto lfs = s.find("lfs"); lfs != s.end() && lfs->is_object()) f.sha256 = lfs->value("sha256", "");
        else f.git_sha1 = s.value("blobId", "");
        if (f.sha256.empty() && f.git_sha1.empty())
            throw PullError(502, "hf.co/" + plan.repo + ": no checksum for " + f.name);
        has_ir |= f.name == "openvino_model.xml" || f.name == "openvino_language_model.xml";
        plan.files.push_back(std::move(f));
    }
    if (!has_ir)
        throw PullError(400, "hf.co/" + plan.repo +
                                 " is not an OpenVINO IR model (no openvino_model.xml): convert it with scripts/convert.sh");
    // Primero los archivos pequenos (configuracion), luego los pesos.
    std::stable_sort(plan.files.begin(), plan.files.end(),
                     [](const PullFile& a, const PullFile& b) { return a.sha256.empty() && !b.sha256.empty(); });
    return plan;
}

void run_pull(const PullPlan& plan, const fs::path& models_dir, const PullProgress& progress) {
    const fs::path dest = models_dir / plan.dir;
    const fs::path work = models_dir / ".partial" / plan.dir;
    PullLock lock(models_dir / ".partial" / (plan.dir + ".lock"), work);
    auto send = [&](const json& j) {
        if (!progress(j)) throw PullCancelled();
    };
    send({{"status", "pulling manifest"}});

    // Barras de progreso como las capas de Ollama: una por archivo grande y una para la configuracion.
    struct Bar {
        std::string digest, status;
        uint64_t total = 0;
        int64_t completed = 0;
        steady::time_point last{};
    };
    std::map<std::string, Bar> bars;
    std::vector<std::string> order;
    auto bar_key = [](const PullFile& f) { return f.sha256.empty() ? std::string("config") : f.name; };
    for (auto& f : plan.files) {
        auto key = bar_key(f);
        if (!bars.count(key)) {
            order.push_back(key);
            bars[key] = f.sha256.empty() ? Bar{"config", "pulling config files"}
                                         : Bar{"sha256:" + f.sha256, "pulling " + f.name};
        }
        bars[key].total += f.size;
    }
    auto emit = [&](Bar& b, bool force) {
        auto now = steady::now();
        if (!force && now - b.last < std::chrono::milliseconds(250)) return true;
        b.last = now;
        return progress({{"status", b.status},
                         {"digest", b.digest},
                         {"total", b.total},
                         {"completed", std::max<int64_t>(0, b.completed)}});
    };

    std::error_code ec;
    if (fs::exists(dest, ec)) {
        auto marker = read_marker(dest);
        if (!marker)
            throw PullError(409, (models_dir / plan.dir).string() +
                                     " already exists and was not created by `ov-serve pull`: delete or rename it first");
        bool current = marker->value("repo", "") == plan.repo && marker->value("revision", "") == plan.revision;
        for (auto& f : plan.files)
            current &= fs::exists(dest / f.name, ec) && fs::file_size(dest / f.name, ec) == f.size;
        if (current) {  // ya esta al dia
            for (auto& k : order) {
                bars[k].completed = static_cast<int64_t>(bars[k].total);
                if (!emit(bars[k], true)) throw PullCancelled();
            }
            send({{"status", "success"}});
            return;
        }
        // Version anterior: se completa en .partial (los archivos que no cambian no se vuelven a bajar).
        if (!fs::exists(work, ec)) {
            fs::create_directories(work.parent_path());
            fs::rename(dest, work);
        }
    }
    fs::create_directories(work);

    for (auto& f : plan.files) {
        Bar& b = bars[bar_key(f)];
        download_file(plan, f, work / f.name, [&](int64_t delta) {
            b.completed += delta;
            return emit(b, false);
        });
        if (b.completed >= static_cast<int64_t>(b.total) && !emit(b, true)) throw PullCancelled();
    }
    send({{"status", "verifying sha256 digest"}});  // ya verificado al descargar cada archivo

    // Fuera lo que no es de esta version del modelo (p. ej. archivos de la anterior).
    std::set<fs::path> keep;
    for (auto& f : plan.files) keep.insert(work / f.name);
    std::vector<fs::path> stale;
    for (auto& e : fs::recursive_directory_iterator(work, ec))
        if (e.is_regular_file() && !keep.count(e.path()) && e.path().filename() != kMarker) stale.push_back(e.path());
    for (auto& p : stale) fs::remove(p, ec);

    send({{"status", "writing manifest"}});
    {
        std::ofstream m(work / kMarker);
        m << json{{"name", plan.name}, {"repo", plan.repo}, {"revision", plan.revision}, {"pulled_at", rfc3339()}}
                 .dump(2)
          << "\n";
    }
    if (fs::exists(dest, ec)) fs::remove_all(dest);  // solo llega aqui si dest es de un pull anterior
    fs::create_directories(dest.parent_path());
    fs::rename(work, dest);
    send({{"status", "success"}});
}

int pull_command(const std::string& name, const fs::path& models_dir, bool dry_run) {
    PullPlan plan;
    try {
        plan = resolve_pull(name);
    } catch (const PullError& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    std::cout << plan.name << " <- hf.co/" << plan.repo << "  (" << human_size(plan.total_size()) << ", "
              << plan.files.size() << " files)\n";
    if (dry_run) {
        for (auto& f : plan.files) std::cout << "  " << std::setw(10) << human_size(f.size) << "  " << f.name << "\n";
        std::cout << "Destination: " << (models_dir / plan.dir).string() << "\n";
        return 0;
    }
    const bool tty = isatty(STDOUT_FILENO);
    std::string current;
    steady::time_point started;
    int64_t start_bytes = 0;
    std::set<std::string> printed;
    auto render = [&](const json& j) {
        const std::string status = j.value("status", "");
        if (!j.contains("digest")) {
            if (!current.empty() && tty) std::cout << "\n";
            current.clear();
            std::cout << status << "\n" << std::flush;
            return true;
        }
        const std::string digest = j["digest"];
        const auto total = j.value("total", uint64_t{0});
        const auto done = j.value("completed", uint64_t{0});
        if (digest != current) {
            if (!current.empty() && tty) std::cout << "\n";
            current = digest;
            started = steady::now();
            start_bytes = static_cast<int64_t>(done);
        }
        const int pct = total ? static_cast<int>(done * 100 / total) : 100;
        if (tty) {
            double secs = std::chrono::duration<double>(steady::now() - started).count();
            std::string speed;
            if (secs > 1 && done < total)
                speed = "  " + human_size(static_cast<uint64_t>((static_cast<int64_t>(done) - start_bytes) / secs)) + "/s";
            std::cout << "\r" << status << "  " << std::setw(3) << pct << "%  " << human_size(done) << " / "
                      << human_size(total) << speed << "\033[K" << std::flush;
        } else if (done >= total && printed.insert(digest).second) {  // sin terminal: una linea por archivo
            std::cout << status << "  " << human_size(total) << "\n";
        }
        return true;
    };
    try {
        run_pull(plan, models_dir, render);
    } catch (const std::exception& e) {
        std::cout << (tty && !current.empty() ? "\n" : "") << std::flush;
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    std::cout << "Model " << plan.name << " ready in " << (models_dir / plan.dir).string() << "\n";
    return 0;
}

}  // namespace ovs
