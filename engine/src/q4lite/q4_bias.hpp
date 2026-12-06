// Per-request Qwen4 token logit bias: stdlib only, shared by plain and MTP sampling.
#pragma once
#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace strata::q4lite {

using LogitBias = std::vector<std::pair<int, float>>;

// GEN logit_bias=ID:BIAS,ID:BIAS,...  The HTTP layer normalises and validates
// these, but the native line protocol is also used directly: fail closed here.
inline bool parse_logit_bias(const std::string& value, LogitBias& out, std::string& err) {
    if (value.empty()) { err = "logit_bias: empty list"; return false; }
    LogitBias parsed;
    size_t pos = 0;
    for (;;) {
        const size_t end = value.find(',', pos);
        const std::string entry = value.substr(pos, end == std::string::npos ? end : end - pos);
        const size_t sep = entry.find(':');
        if (sep == 0 || sep == std::string::npos || sep + 1 == entry.size() || entry.find(':', sep + 1) != std::string::npos) {
            err = "logit_bias: expected token_id:bias"; return false;
        }
        const std::string id_str = entry.substr(0, sep);
        if (!std::all_of(id_str.begin(), id_str.end(), [](unsigned char c) { return c >= '0' && c <= '9'; })) {
            err = "logit_bias: token ID must be a non-negative integer"; return false;
        }
        errno = 0;
        char* tail = nullptr;
        const long long id = std::strtoll(id_str.c_str(), &tail, 10);
        if (errno || *tail || id > INT_MAX) { err = "logit_bias: token ID is out of range"; return false; }
        const std::string bias_str = entry.substr(sep + 1);
        errno = 0;
        const double bias = std::strtod(bias_str.c_str(), &tail);
        if (errno || *tail || !std::isfinite(bias) || bias < -100.0 || bias > 100.0) {
            err = "logit_bias: expected finite bias in [-100,100]"; return false;
        }
        parsed.emplace_back(static_cast<int>(id), static_cast<float>(bias));
        if (end == std::string::npos) break;
        pos = end + 1;
    }
    std::sort(parsed.begin(), parsed.end());
    for (size_t i = 1; i < parsed.size(); ++i)
        if (parsed[i - 1].first == parsed[i].first) {
            err = "logit_bias: duplicate token ID"; return false;
        }
    out = std::move(parsed);
    return true;
}

inline bool logit_bias_ids_valid(const LogitBias& bias, int vocab) {
    return std::all_of(bias.begin(), bias.end(), [vocab](const auto& b) { return b.first >= 0 && b.first < vocab; });
}

// Match Strata's generic engine: -100 is a hard ban; other biases add to raw
// logits *before* repetition/frequency/presence penalties and sampling filters.
inline void apply_logit_bias(float* logits, int vocab, const LogitBias& bias) {
    for (const auto& [token, value] : bias) {
        if (token < 0 || token >= vocab) continue; // guarded by request admission
        if (value <= -100.0f) logits[token] = -std::numeric_limits<float>::infinity();
        else logits[token] += value;
    }
}

}  // namespace strata::q4lite
