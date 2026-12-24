/*
 * SPDX-License-Identifier: BSD-2-Clause
 * Copyright (c) 2026 The Blueberry Pie OS Authors
 */
/* Text for a terminal: complete UTF-8 characters, and no control characters, with which a model could change the terminal. */
#ifndef PIELLM_TEXT_H
#define PIELLM_TEXT_H

#include <cstdint>
#include <string>

class Cleaner {
public:
    /* Text can come in pieces that end within a character. */
    std::string clean(const std::string &text)
    {
        std::string out;
        for (const char character : text) add(static_cast<unsigned char>(character), &out);
        return out;
    }
    /* The text is at its end. */
    std::string end()
    {
        std::string out;
        if (fLeft != 0) out = kUnknown;
        fLeft = 0;
        return out;
    }
private:
    static constexpr const char *kUnknown = "\xef\xbf\xbd";
    void add(unsigned char c, std::string *out)
    {
        if (fLeft != 0 && (c & 0xc0) == 0x80) {
            fHeld += char(c);
            fValue = fValue << 6 | (c & 0x3f);
            if (--fLeft == 0) finish(out);
            return;
        }
        if (fLeft != 0) *out += kUnknown;
        fLeft = 0;
        fHeld.assign(1, char(c));
        if (c < 0x80) {
            if (c == '\n' || c == '\t' || (c >= 0x20 && c != 0x7f)) *out += char(c);
        } else if (c >= 0xc2 && c < 0xe0) begin(1, c & 0x1f, 0x80);
        else if (c >= 0xe0 && c < 0xf0) begin(2, c & 0x0f, 0x800);
        else if (c >= 0xf0 && c < 0xf5) begin(3, c & 0x07, 0x10000);
        else *out += kUnknown;
    }
    void begin(int left, uint32_t value, uint32_t least)
    {
        fLeft = left;
        fValue = value;
        fLeast = least;
    }
    void finish(std::string *out)
    {
        if (fValue < fLeast || fValue > 0x10ffff || (fValue >= 0xd800 && fValue < 0xe000)) *out += kUnknown;
        else if (fValue >= 0xa0) *out += fHeld;
    }
    std::string fHeld;
    int fLeft = 0;
    uint32_t fValue = 0, fLeast = 0;
};

#endif
