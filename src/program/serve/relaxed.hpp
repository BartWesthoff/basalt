// src/program/serve/relaxed.hpp - relaxed drafting (lossy, opt-in, --relaxed-drafting / a request's relax=P).
//
// A sampled request keeps a draft its row gives probability P or more, even when the row's own draw differs: the output
// at that row is then the draft.  The rows after it followed the draft, so the window goes on as if the draw had matched.
// Exact always: a greedy request, one with a logit bias, logprobs or the quality gate (the request never arms it), a window
// under a grammar or of a session that fills no DecodeRequest::draft_probs (the caller passes zeros), control tokens, and
// every token between the tool-call tags.  docs/precision/qwen38-flash-next.md#relaxed-drafting
#pragma once

#include "basalt/model/adapter.hpp"

#include <cstdint>

namespace basalt::program::serve {

struct Relaxed {
    basalt::model::RelaxedDrafting rule{};
    float p = 0.0f;         ///< this request's threshold; 0: exact
    bool in_call = false;   ///< the reply is between the tool-call tags
    int64_t kept = 0;       ///< drafts the rule kept that the exact comparison would not have

    /// A request begins: `ids[0, n)` is its prompt (it may end inside a tool call).
    template <class Id>
    void begin(const basalt::model::RelaxedDrafting& r, float threshold, const Id* ids, int64_t n) {
        rule = r;
        p = threshold;
        in_call = false;
        kept = 0;
        if (p <= 0.0f || rule.call_open < 0) return;
        for (int64_t i = n - 1; i >= 0; --i) {
            if ((int64_t) ids[i] == rule.call_close) break;
            if ((int64_t) ids[i] == rule.call_open) { in_call = true; break; }
        }
    }
    /// Every token the reply sends, in order.
    void note(int64_t tok) { note(tok, in_call); }
    /// The window's accepted drafts.  `win[1, T)`: the drafts; `out[t]`: row t's own pick, replaced by the draft the rule
    /// keeps; `q[t]`: the probability row t gave win[t + 1] (0: unknown, the row stays exact).
    int accept(const int32_t* win, int32_t* out, const float* q, int T) {
        int a = 0;
        bool call = in_call;
        for (; a < T - 1; ++a) {
            const int32_t d = win[a + 1];
            if (d != out[a]) {
                if (p <= 0.0f || call || (int64_t) d >= rule.special_from || !(q[a] >= p)) break;
                out[a] = d;
                ++kept;
            }
            note(d, call);
        }
        return a;
    }

private:
    void note(int64_t tok, bool& call) const {
        if (tok == rule.call_open) call = true;
        else if (tok == rule.call_close) call = false;
    }
};

}  // namespace basalt::program::serve
