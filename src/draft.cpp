/*
 * SPDX-License-Identifier: BSD-2-Clause
 * Copyright (c) 2026 The Blueberry Pie OS Authors
 */
#include "draft.h"
#include <algorithm>

Drafter::Tokens
Drafter::propose(const Tokens &history, size_t limit) const
{
    const size_t end = history.size();
    size_t best = 0, from = 0;
    /* The latest of the longest matches. */
    for (size_t at = end; at-- > 1 && best < kLongest;) {
        size_t same = 0;
        while (same < kLongest && same < at && history[at - 1 - same] == history[end - 1 - same]) ++same;
        if (same > best) {
            best = same;
            from = at;
        }
    }
    if (best < fNeeded) return {};
    /* The NPU takes up to 16 rows at once: the last token and 7 or 15 guesses. */
    const size_t count = std::min({limit, end - from, size_t(best >= kLong ? 15 : 7)});
    return Tokens(history.begin() + long(from), history.begin() + long(from + count));
}

void
Drafter::learn(size_t proposed, size_t right)
{
    if (proposed == 0) return;
    /* A guess costs about as much as one or two more tokens. */
    if (right >= 3) fNeeded = kLeast;
    else if (right < 2) fNeeded = std::min(fNeeded + 1, kMost);
}
