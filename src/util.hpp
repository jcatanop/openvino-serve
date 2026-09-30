#pragma once

#include <chrono>
#include <cstdint>
#include <string>

namespace ovs {

using Clock = std::chrono::system_clock;

// Fecha en formato RFC3339 con nanosegundos, como la devuelve Ollama ("2024-01-01T12:00:00.123456789Z").
std::string rfc3339(Clock::time_point tp = Clock::now());

// Nanosegundos transcurridos entre dos instantes (Ollama reporta duraciones en ns).
int64_t ns_between(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b);

// Tamano legible por humanos, p.ej. "4.7 GB".
std::string human_size(uint64_t bytes);

std::string expand_home(const std::string& path);

}  // namespace ovs
