/*
 * SPDX-License-Identifier: BSD-2-Clause
 * Copyright (c) 2026 The Blueberry Pie OS Authors
 */
/* Guesses the next tokens: what followed the last words when they stood in the conversation before. */
#ifndef PIELLM_DRAFT_H
#define PIELLM_DRAFT_H

#include <cstddef>
#include <cstdint>
#include <vector>

class Drafter {
public:
    using Tokens = std::vector<int32_t>;
    /* At most limit tokens that may follow history, or none. */
    Tokens propose(const Tokens &history, size_t limit) const;
    /* How many of the proposed tokens were right. */
    void learn(size_t proposed, size_t right);
private:
    /* This many tokens at the end must have stood there before. Bad guesses raise it. */
    size_t fNeeded = kLeast;
    static constexpr size_t kLeast = 3, kMost = 8, kLong = 8, kLongest = 16;
};

#endif
