# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026 The Blueberry Pie OS Authors
#
# make [PIETOOLCHAIN=DIR] [PIE_SYSROOT=DIR] [O=DIR]
# make install DESTDIR=DIR [O=DIR]

PIETOOLCHAIN ?= /usr/lib/pietoolchain
PIE_SYSROOT ?= $(PIETOOLCHAIN)/toolchain/sdk/MacOSX.platform/Developer/SDKs/MacOSX.sdk
O ?= build
override O := $(abspath $(O))
override PIE_SYSROOT := $(abspath $(PIE_SYSROOT))
PIE_CXX ?= $(PIETOOLCHAIN)/toolchain/bin/c++
TARGET := -arch arm64 -mcpu=generic -mmacosx-version-min=26.5
CXXFLAGS ?= $(TARGET) -Os -g
LDFLAGS ?= $(TARGET)

CHAT := $(O)/chat
OBJECTS := $(patsubst src/%.cpp,$(O)/%.o,$(wildcard src/*.cpp))
ENVIRONMENT := PIE_SDKROOT=$(PIE_SYSROOT)

all: $(CHAT)

$(O)/%.o: src/%.cpp $(wildcard src/*.h)
	@mkdir -p $(@D)
	$(ENVIRONMENT) $(PIE_CXX) $(CXXFLAGS) -O2 -isysroot $(PIE_SYSROOT) -std=c++17 -Wall -Wextra -Werror -c $< -o $@

$(CHAT): $(OBJECTS)
	$(ENVIRONMENT) $(PIE_CXX) $(LDFLAGS) -isysroot $(PIE_SYSROOT) $^ -lllama -lggml -lggml-base -o $@

install: $(CHAT)
	install -d $(DESTDIR)/usr/bin $(DESTDIR)/usr/libexec/piellm $(DESTDIR)/usr/share/piellm
	install -m 755 pie-llm $(DESTDIR)/usr/bin/
	install -m 755 $(CHAT) $(DESTDIR)/usr/libexec/piellm/
	install -m 644 models $(DESTDIR)/usr/share/piellm/

.PHONY: all install
