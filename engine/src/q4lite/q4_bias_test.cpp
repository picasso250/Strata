#include "q4_bias.hpp"
#include <cstdio>
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #expr, __FILE__, __LINE__); return 1; } } while (false)
#include <cmath>
#include <string>
#include <vector>
using namespace strata::q4lite;

int main() {
    LogitBias bias;
    std::string err;
    CHECK(parse_logit_bias("4:-2,1:3.5,2:-100", bias, err));
    CHECK(bias.size() == 3 && bias[0].first == 1 && bias[1].first == 2);
    CHECK(logit_bias_ids_valid(bias, 5));
    CHECK(!logit_bias_ids_valid(bias, 4));
    float logits[] = {0.5f, 1.0f, 3.0f, 2.0f, 5.0f};
    apply_logit_bias(logits, 5, bias);
    CHECK(logits[0] == 0.5f);
    CHECK(logits[1] == 4.5f);
    CHECK(std::isinf(logits[2]) && logits[2] < 0);
    CHECK(logits[3] == 2.0f && logits[4] == 3.0f);
    const float untouched[] = {1.0f, 2.0f};
    float same[] = {1.0f, 2.0f};
    apply_logit_bias(same, 2, LogitBias{});
    CHECK(same[0] == untouched[0] && same[1] == untouched[1]);
    for (const auto& bad : {"", "1:", ":1", "-1:2", "1:2,1:3", "1:nan",
                             "1:inf", "1:101", "1:-101", "1:2,", "1:2:3", "2147483648:1"}) {
        LogitBias tmp;
        CHECK(!parse_logit_bias(bad, tmp, err));
    }
    CHECK(parse_logit_bias("0:0,3:2.5", bias, err));
    CHECK(bias.size() == 2 && bias[0].first == 0);
}
