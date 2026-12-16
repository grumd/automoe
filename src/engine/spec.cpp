#include "engine/spec.h"

#include <algorithm>
#include <cmath>
#include <format>

namespace am {

void SuffixDrafter::append(int32_t token) {
    hist_.push_back(token);
    const int32_t end = int32_t(hist_.size()) - 1;
    if (end < 2) {
        prev_.push_back(-1);
        return;
    }
    const uint64_t key = trigram_key(hist_[size_t(end - 2)], hist_[size_t(end - 1)], token);
    auto it = head_.find(key);
    prev_.push_back(it != head_.end() ? it->second : -1);
    head_[key] = end;
}

void SuffixDrafter::append(std::span<const int32_t> tokens) {
    hist_.reserve(hist_.size() + tokens.size());
    prev_.reserve(prev_.size() + tokens.size());
    for (int32_t t : tokens)
        append(t);
}

SuffixDrafter::Proposal SuffixDrafter::propose(int max_k) const {
    const int32_t n = int32_t(hist_.size());
    if (n < 4 || max_k <= 0)
        return {};
    const int32_t cur = n - 1;
    const uint64_t key = trigram_key(hist_[size_t(cur - 2)], hist_[size_t(cur - 1)], hist_[size_t(cur)]);
    auto it = head_.find(key);
    if (it == head_.end())
        return {};

    int32_t p = it->second;
    int32_t best_end = -1;
    int best_len = 0;
    int seen = 0;
    while (p >= 0 && seen < kWays) {
        if (p < cur) {
            ++seen;
            int len = 3;
            while (len < kMaxMatch && len <= p && hist_[size_t(p - len)] == hist_[size_t(cur - len)])
                ++len;
            if (len > best_len) {
                best_len = len;
                best_end = p;
            }
        }
        p = prev_[size_t(p)];
    }
    if (best_len < kMinMatch)
        return {};

    const int32_t avail = std::min<int32_t>(cur - best_end, max_k);
    Proposal out;
    out.match_len = best_len;
    out.drafts.assign(hist_.begin() + best_end + 1, hist_.begin() + best_end + 1 + avail);
    return out;
}

namespace {

constexpr std::array<int, 3> kBuckets = {6, 12, 24};
constexpr std::array<double, 4> kPriorQ = {0.75, 0.88, 0.93, 0.96};
constexpr double kPriorN = 4.0;
constexpr std::array<double, DraftPolicy::kMaxWidth + 1> kShape = {
    0.0, 1.0, 1.6, 1.9, 2.2, 2.5, 2.8, 3.1, 3.4, 3.7, 4.0, 4.3, 4.6, 4.9, 5.2, 5.5, 5.8};
constexpr double kCostAlpha = 0.1;
constexpr double kDecay = 0.97;
constexpr int kProbes = 3;
constexpr double kProbeQ = 0.85;

} // namespace

DraftPolicy::DraftPolicy(int max_t, double margin)
    : max_t_(std::clamp(max_t, 1, kMaxWidth)), margin_(margin) {}

int DraftPolicy::bucket(int match_len) {
    for (int i = 0; i < int(kBuckets.size()); ++i)
        if (match_len < kBuckets[size_t(i)])
            return i;
    return int(kBuckets.size());
}

double DraftPolicy::rate(int match_len) const {
    const int b = bucket(match_len);
    return (ok_[size_t(b)] + kPriorN * kPriorQ[size_t(b)]) / (ok_[size_t(b)] + bad_[size_t(b)] + kPriorN);
}

double DraftPolicy::cost_ms(int t) const {
    t = std::clamp(t, 1, max_t_);
    if (cost_n_[size_t(t)] > 0.0)
        return cost_[size_t(t)];
    double num = 0.0;
    double den = 0.0;
    for (int u = 1; u <= max_t_; ++u) {
        if (cost_n_[size_t(u)] > 0.0) {
            const double w = std::min(cost_n_[size_t(u)], 20.0);
            num += w * cost_[size_t(u)] * kShape[size_t(t)] / kShape[size_t(u)];
            den += w;
        }
    }
    return den > 0.0 ? num / den : kShape[size_t(t)];
}

int DraftPolicy::choose(int k_avail, int match_len) {
    k_avail = std::min(k_avail, max_t_ - 1);
    if (k_avail <= 0)
        return 0;
    const double q = rate(match_len);
    const double base = 1.0 / cost_ms(1);
    double e = 1.0;
    double qi = 1.0;
    double best = 0.0;
    int best_k = 0;
    for (int k = 1; k <= k_avail; ++k) {
        qi *= q;
        e += qi;
        const double r = e / cost_ms(k + 1);
        if (r > best) {
            best = r;
            best_k = k;
        }
    }
    if (best_k > 0 && best > base * (1.0 + margin_))
        return best_k;
    const int t_full = k_avail + 1;
    if (q >= kProbeQ && cost_n_[size_t(t_full)] + double(tried_[size_t(t_full)]) < double(kProbes)) {
        ++tried_[size_t(t_full)];
        return k_avail;
    }
    return 0;
}

void DraftPolicy::observe_cost(int t, double ms) {
    if (t < 1 || t > max_t_ || ms <= 0.0)
        return;
    if (warm_[size_t(t)] < 2) {
        ++warm_[size_t(t)];
        return;
    }
    if (cost_n_[size_t(t)] > 0.0)
        ms = std::min(ms, 2.0 * cost_[size_t(t)]);
    const double alpha = std::max(kCostAlpha, 1.0 / (cost_n_[size_t(t)] + 1.0));
    cost_[size_t(t)] = cost_n_[size_t(t)] == 0.0 ? ms : (1.0 - alpha) * cost_[size_t(t)] + alpha * ms;
    cost_n_[size_t(t)] += 1.0;
}

void DraftPolicy::observe_round(int drafts, int accepted, int match_len) {
    const int b = bucket(match_len);
    ok_[size_t(b)] = kDecay * ok_[size_t(b)] + double(accepted);
    bad_[size_t(b)] = kDecay * bad_[size_t(b)] + (accepted < drafts ? 1.0 : 0.0);
}

NgramDrafter::NgramDrafter(int n_max) : max_drafts_(std::clamp(n_max, 1, DraftPolicy::kMaxWidth)) {}

std::string NgramDrafter::config_text() const {
    return std::format("k={}", max_drafts_);
}

DraftRequirements NgramDrafter::requirements() const {
    return {.max_drafts = max_drafts_, .verify = VerifyMode::Chain};
}

Status NgramDrafter::bind(const BoundTarget& target) {
    slots_.assign(size_t(std::max(target.max_seqs, 0)), {});
    return {};
}

Status NgramDrafter::on_admit(int seq, int64_t cached_cells) {
    (void)cached_cells;
    if (seq < 0 || size_t(seq) >= slots_.size())
        return make_error("ngram: draft slot {} is outside [0, {})", seq, slots_.size());
    slots_[size_t(seq)] = {};
    return {};
}

void NgramDrafter::on_finish(int seq) {
    if (seq >= 0 && size_t(seq) < slots_.size())
        slots_[size_t(seq)] = {};
}

Status NgramDrafter::on_target_step(const TargetStep& step) {
    if (step.kind == TargetStep::Kind::Verify && step.source == this)
        policy_.observe_round(step.n_tokens - 1, step.n_accepted - 1, slots_[size_t(step.seq)].match_len);
    return {};
}

Proposal NgramDrafter::propose(const DraftQuery& query, const DraftStaging& staging) {
    Slot& slot = slots_[size_t(query.seq)];
    if (slot.history.size() < query.tokens.size())
        slot.history.append(query.tokens.subspan(slot.history.size()));
    // The policy, not n_max, caps the round: it sees the whole verify window.
    const SuffixDrafter::Proposal prop = slot.history.propose(query.max_k);
    const int n = policy_.choose(int(prop.drafts.size()), prop.match_len);
    if (n <= 0)
        return {};
    for (int j = 0; j < n; ++j)
        stage_one_hot(staging, j, prop.drafts[size_t(j)]);
    slot.match_len = prop.match_len;
    return {.n = n, .outcome = DraftOutcome::Proposed};
}

void NgramDrafter::set_window(int verify_width) {
    policy_ = DraftPolicy(verify_width);
}

void NgramDrafter::observe_cost(int width, double ms) {
    policy_.observe_cost(width, ms);
}

} // namespace am
