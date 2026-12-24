/*
 * SPDX-License-Identifier: BSD-2-Clause
 * Copyright (c) 2026 The Blueberry Pie OS Authors
 */
/* usage: chat [--greedy] [--no-drafts] [--statistics] [--threads=N] MODEL TITLE
 *        a conversation with the model in the file MODEL. pie-llm chat starts it.
 *        --greedy      always the likeliest word
 *        --no-drafts   one token at a time
 *        --threads=N   instead of 2 with the NPU, and all cores but one without
 *        --statistics  the number of steps and drafts at the end */
#include "draft.h"
#include "text.h"
#include <ggml-backend.h>
#include <llama.h>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#ifndef PIELLM_BACKENDS
#define PIELLM_BACKENDS "/usr/lib"
#endif

namespace {

using Tokens = Drafter::Tokens;
using Clock = std::chrono::steady_clock;

#ifndef PIELLM_CONTEXT
#define PIELLM_CONTEXT 4096
#endif
const int32_t kContext = PIELLM_CONTEXT, kBatch = 512, kOutputs = 16;
/* Small models can repeat themselves without end. */
const size_t kLongestAnswer = 1024, kLongestLine = 65536;
volatile std::sig_atomic_t gStop = 0;
/* Ctrl-C also writes here, so that it wakes the program while it waits for a line. */
int gWake[2] = {-1, -1};
bool gQuiet = false;

struct Options {
    bool greedy = false, drafts = true, statistics = false;
    int threads = 0;
};

void
stop(int)
{
    const int kept = errno;
    gStop = 1;
    const ssize_t written = write(gWake[1], "", 1);
    (void)written;
    errno = kept;
}

/* Forget a Ctrl-C that has done its work. */
void
clear_stop()
{
    char some[16];
    gStop = 0;
    while (read(gWake[0], some, sizeof(some)) > 0);
}

void
log(ggml_log_level level, const char *text, void *)
{
    static bool error = false;
    if (level != GGML_LOG_LEVEL_CONT) error = level == GGML_LOG_LEVEL_ERROR;
    /* A stopped step is an error for llama.cpp. */
    if (error && !gQuiet && gStop == 0) fputs(text, stderr);
}

class Input {
public:
    enum Result { Line, TooLong, End, Interrupted, Failed };
    /* Ctrl-C empties a terminal's line, even one that is ready. A read must not wait then. The terminal is opened again
     * for that, because the shell shares the first one. */
    Input()
    {
        const char *name = isatty(STDIN_FILENO) != 0 ? ttyname(STDIN_FILENO) : nullptr;
        const int own = name != nullptr ? ::open(name, O_RDONLY | O_NONBLOCK | O_NOCTTY | O_CLOEXEC) : -1;
        if (own >= 0) fFile = own;
    }
    Result line(std::string *line)
    {
        bool too_long = false;
        for (;;) {
            const size_t end = fHeld.find('\n', fSearched);
            if (end != std::string::npos) {
                line->assign(fHeld, 0, end);
                fHeld.erase(0, end + 1);
                fSearched = 0;
                return too_long || line->size() > kLongestLine ? TooLong : Line;
            }
            if (fHeld.size() > kLongestLine) {
                too_long = true;
                fHeld.clear();
            }
            fSearched = fHeld.size();
            if (fEnd) {
                line->swap(fHeld);
                fHeld.clear();
                fSearched = 0;
                return too_long ? TooLong : line->empty() ? End : Line;
            }
            pollfd ready[2] = {{fFile, POLLIN, 0}, {gWake[0], POLLIN, 0}};
            /* A Ctrl-C after this comparison ends the poll. */
            if (gStop == 0 && poll(ready, 2, -1) < 0 && errno != EINTR) return Failed;
            if (gStop != 0) {
                fHeld.clear();
                fSearched = 0;
                return Interrupted;
            }
            if (ready[1].revents != 0) clear_stop();
            if (ready[0].revents == 0) continue;
            char part[4096];
            const ssize_t got = read(fFile, part, sizeof(part));
            if (got < 0 && errno != EINTR && errno != EAGAIN) return Failed;
            if (got == 0) fEnd = true;
            if (got > 0) fHeld.append(part, size_t(got));
        }
    }
private:
    std::string fHeld;
    size_t fSearched = 0;
    bool fEnd = false;
    int fFile = STDIN_FILENO;
};

class Chat {
public:
    ~Chat()
    {
        llama_sampler_free(fSampler);
        llama_batch_ext_free(fBatch);
        llama_free(fContext);
        llama_model_free(fModel);
    }
    bool open(const char *path, const Options &options);
    /* Print the answer. False if the program cannot go on. */
    bool answer(const std::string &question);
    bool on_npu() const { return fNpu; }
    void statistics() const
    {
        fprintf(stderr, "%zu tokens, %zu steps, %zu guesses, %zu right\n", fMade, fSteps, fGuesses, fRight);
    }
private:
    enum Result { Done, Stopped, Failed };
    bool load(const char *path, ggml_backend_reg_t npu);
    bool learn_format();
    Tokens tokens_of(const std::string &text, bool special, bool first = false) const;
    std::string piece_of(int32_t token) const;
    Result decode(size_t results);
    bool keep_first(size_t count);
    bool make_room(size_t needed);
    void print(int32_t token);

    Options fOptions;
    llama_model *fModel = nullptr;
    llama_context *fContext = nullptr;
    llama_batch_ext *fBatch = nullptr;
    llama_sampler *fSampler = nullptr;
    const llama_vocab *fVocab = nullptr;
    Drafter fDrafter;
    Cleaner fCleaner;
    /* What the model's format has before the conversation, and around each question and answer. */
    Tokens fOpening, fQuestion, fAnswer, fClosing;
    /* The conversation. The model has read the first fRead tokens of it. */
    Tokens fHistory;
    size_t fRead = 0;
    /* Where in fHistory each question begins. */
    std::vector<size_t> fTurns;
    /* The model has to move its memory with the next step. That must not be interrupted. */
    bool fMoving = false;
    bool fNpu = false;
    size_t fMade = 0, fSteps = 0, fGuesses = 0, fRight = 0;
};

Tokens
Chat::tokens_of(const std::string &text, bool special, bool first) const
{
    Tokens tokens(text.size() + 8);
    int32_t count = llama_tokenize(fVocab, text.data(), int32_t(text.size()), tokens.data(), int32_t(tokens.size()), first, special);
    if (count < 0 && count != INT32_MIN) {
        tokens.resize(size_t(-count));
        count = llama_tokenize(fVocab, text.data(), int32_t(text.size()), tokens.data(), int32_t(tokens.size()), first, special);
    }
    tokens.resize(size_t(std::max(count, 0)));
    return tokens;
}

std::string
Chat::piece_of(int32_t token) const
{
    std::string piece(64, '\0');
    int32_t length = llama_token_to_piece(fVocab, token, &piece[0], int32_t(piece.size()), 0, false);
    if (length < 0) {
        piece.resize(size_t(-length));
        length = llama_token_to_piece(fVocab, token, &piece[0], int32_t(piece.size()), 0, false);
    }
    piece.resize(size_t(std::max(length, 0)));
    return piece;
}

/* Take the model's chat format apart with a conversation of known words. So a question never is a part of the format, and
 * nobody can type its special words. */
bool
Chat::learn_format()
{
    const char *format = llama_model_chat_template(fModel, nullptr);
    if (format == nullptr) format = "chatml";
    const std::string question = "THE-QUESTION", answer = "THE-ANSWER";
    const llama_chat_message messages[] = {
        {"system", "You are a helpful assistant."}, {"user", question.c_str()}, {"assistant", answer.c_str()}
    };
    const auto write = [&](size_t count, bool answer_follows) {
        std::string text(4096, '\0');
        const int32_t used = llama_chat_apply_template(format, messages, count, answer_follows, &text[0], int32_t(text.size()));
        text.resize(used < 0 || size_t(used) > text.size() ? 0 : size_t(used));
        return text;
    };
    const std::string opening = write(1, false), asked = write(2, true), whole = write(3, false);
    const size_t at = asked.find(question), to = whole.find(answer);
    if (at == std::string::npos || to == std::string::npos || asked.compare(0, opening.size(), opening) != 0 ||
        at < opening.size() || whole.compare(0, to, asked) != 0) return false;
    std::string before_answer = asked.substr(at + question.size());
    /* An empty thought keeps such a model from thinking aloud. */
    if (strstr(format, "enable_thinking") != nullptr) before_answer += "<think>\n\n</think>\n\n";
    fOpening = tokens_of(opening, true, true);
    fQuestion = tokens_of(asked.substr(opening.size(), at - opening.size()), true);
    fAnswer = tokens_of(before_answer, true);
    fClosing = tokens_of(whole.substr(to + answer.size()), true);
    return true;
}

/* The model and its memory, with the NPU if there is one. */
bool
Chat::load(const char *path, ggml_backend_reg_t npu)
{
    llama_model_params model = llama_model_default_params();
    model.n_gpu_layers = 0;
    fModel = llama_model_load_from_file(path, model);
    if (fModel == nullptr) return false;
    if (npu != nullptr) {
        /* The NPU has no room left if it took a part of this model. */
        size_t room = 0, all = 0;
        ggml_backend_dev_memory(ggml_backend_reg_dev_get(npu, 0), &room, &all);
        fNpu = room < all;
    }
    llama_context_params context = llama_context_default_params();
    context.n_ctx = uint32_t(std::min(kContext, llama_model_n_ctx_train(fModel)));
    context.n_batch = context.n_ubatch = kBatch;
    context.n_outputs_max = kOutputs;
    /* The threads wait actively for each other. One that has no core of its own holds up all.
     * With the NPU, more than two are slower. */
    const int threads = fOptions.threads > 0 ? fOptions.threads :
        fNpu ? 2 : std::max(1, int(std::thread::hardware_concurrency()) - 1);
    context.n_threads = context.n_threads_batch = threads;
    context.abort_callback = [](void *moving) { return gStop != 0 && !*static_cast<bool *>(moving); };
    context.abort_callback_data = &fMoving;
    fContext = llama_init_from_model(fModel, context);
    if (fContext != nullptr) return true;
    llama_model_free(fModel);
    fModel = nullptr;
    fNpu = false;
    return false;
}

bool
Chat::open(const char *path, const Options &options)
{
    fOptions = options;
    llama_log_set(log, nullptr);
    ggml_backend_load_all_from_path(PIELLM_BACKENDS);
    ggml_backend_reg_t npu = ggml_backend_reg_by_name("PIENPU");
    if (npu != nullptr && ggml_backend_reg_dev_count(npu) == 0) npu = nullptr;
    gQuiet = npu != nullptr;
    bool loaded = load(path, npu);
    gQuiet = false;
    if (!loaded && npu != nullptr) {
        /* Another program took it, or there is not enough memory for it. */
        ggml_backend_unload(npu);
        loaded = load(path, nullptr);
    }
    if (!loaded) return false;
    fVocab = llama_model_get_vocab(fModel);
    if (!learn_format()) {
        fputs("pie-llm: the model's chat format is not known\n", stderr);
        return false;
    }
    fBatch = llama_batch_ext_init(fContext);
    fSampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (options.greedy) {
        llama_sampler_chain_add(fSampler, llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(fSampler, llama_sampler_init_top_k(40));
        llama_sampler_chain_add(fSampler, llama_sampler_init_top_p(0.9f, 1));
        llama_sampler_chain_add(fSampler, llama_sampler_init_temp(0.7f));
        llama_sampler_chain_add(fSampler, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    }
    fHistory = fOpening;
    return fBatch != nullptr;
}

/* Let the model read the rest of fHistory. It gives a result for each of the last tokens, results in number. */
Chat::Result
Chat::decode(size_t results)
{
    while (fRead != fHistory.size()) {
        /* The step that moves the memory is a small one. */
        const size_t count = std::min(fHistory.size() - fRead, size_t(fMoving ? kOutputs : kBatch));
        llama_batch_ext_clear(fBatch);
        for (size_t i = fRead; i != fRead + count; ++i) {
            const int32_t index = llama_batch_ext_add_token(fBatch, 0, fHistory[i]);
            const llama_pos position = llama_pos(i);
            llama_batch_ext_set_pos(fBatch, index, &position);
            llama_batch_ext_set_output_logits(fBatch, index, i + results >= fHistory.size());
        }
        const int32_t status = llama_process(fContext, LLAMA_PROCESS_TYPE_DECODE, fBatch);
        ++fSteps;
        if (status != 0) {
            /* 2 says that it was interrupted. */
            const bool removed = llama_memory_seq_rm(llama_get_memory(fContext), 0, llama_pos(fRead), -1);
            return status == 2 && removed ? Stopped : Failed;
        }
        fMoving = false;
        fRead += count;
        if (gStop != 0 && fRead != fHistory.size()) return Stopped;
    }
    return Done;
}

/* Take everything after the first count tokens out of the conversation. */
bool
Chat::keep_first(size_t count)
{
    fHistory.resize(count);
    while (!fTurns.empty() && fTurns.back() >= count) fTurns.pop_back();
    if (fRead <= count) return true;
    fRead = count;
    return llama_memory_seq_rm(llama_get_memory(fContext), 0, llama_pos(count), -1);
}

/* Drop the oldest questions with their answers, about half of all, if the model's memory cannot hold needed tokens more.
 * The last question stays. False if that is not enough. */
bool
Chat::make_room(size_t needed)
{
    const size_t whole = llama_n_ctx(fContext), used = fHistory.size() + needed;
    if (used <= whole) return true;
    if (fTurns.empty()) return false;
    const size_t keep = fTurns.front(), least = keep + used - whole;
    const auto turn = std::lower_bound(fTurns.begin(), fTurns.end(), std::max(least, keep + (fHistory.size() - keep) / 2));
    const size_t to = turn != fTurns.end() ? *turn : fTurns.back();
    if (to < least) return false;
    const size_t drop = to - keep;
    llama_memory_t memory = llama_get_memory(fContext);
    fHistory.erase(fHistory.begin() + long(keep), fHistory.begin() + long(to));
    fTurns.erase(fTurns.begin(), std::lower_bound(fTurns.begin(), fTurns.end(), to));
    for (size_t &t : fTurns) t -= drop;
    if (fRead > to && !fMoving && llama_memory_can_shift(memory) &&
        llama_memory_seq_rm(memory, 0, llama_pos(keep), llama_pos(to))) {
        llama_memory_seq_add(memory, 0, llama_pos(to), -1, -llama_pos(drop));
        fRead -= drop;
        fMoving = true;
    } else {
        /* The model reads what follows again. */
        fRead = std::min(fRead, keep);
        if (!llama_memory_seq_rm(memory, 0, llama_pos(fRead), -1)) {
            llama_memory_clear(memory, true);
            fRead = 0;
        }
    }
    return true;
}

void
Chat::print(int32_t token)
{
    const std::string clean = fCleaner.clean(piece_of(token));
    fwrite(clean.data(), 1, clean.size(), stdout);
    fflush(stdout);
}

bool
Chat::answer(const std::string &question)
{
    const Tokens words = tokens_of(question, false);
    fTurns.push_back(fHistory.size());
    for (const Tokens *part : std::initializer_list<const Tokens *>{&fQuestion, &words, &fAnswer})
        fHistory.insert(fHistory.end(), part->begin(), part->end());
    Result result = Stopped;
    const bool fits = make_room(kOutputs);
    if (fits) result = decode(1);
    if (result == Done && gStop != 0) result = Stopped;
    if (result != Done) {
        /* The question was not asked. */
        if (!keep_first(fTurns.back())) return false;
        if (!fits) fputs("pie-llm: this is too long\n", stderr);
        return result == Stopped;
    }
    const Clock::time_point begin = Clock::now();
    size_t made = 0;
    int32_t next = llama_sampler_sample(fSampler, fContext, -1);
    bool room = true;
    while (gStop == 0 && !llama_vocab_is_eog(fVocab, next) && made != kLongestAnswer) {
        /* The model reads this token now or later. From here on it belongs to the conversation. */
        fHistory.push_back(next);
        ++made;
        print(next);
        room = make_room(kOutputs);
        if (!room || made == kLongestAnswer) break;
        /* As many guesses as this loop could do one by one before it makes room again. */
        const size_t free = llama_n_ctx(fContext) - kOutputs - fHistory.size();
        const Tokens guesses = fOptions.drafts ?
            fDrafter.propose(fHistory, std::min({size_t(kOutputs - 1), free, kLongestAnswer - made})) : Tokens();
        const size_t sure = fHistory.size();
        const size_t results = guesses.size() + 1;
        fHistory.insert(fHistory.end(), guesses.begin(), guesses.end());
        result = decode(results);
        size_t right = 0;
        if (result == Done) {
            for (;;) {
                next = llama_sampler_sample(fSampler, fContext, int32_t(right) - int32_t(results));
                if (gStop != 0 || right == guesses.size() || next != guesses[right] || llama_vocab_is_eog(fVocab, next)) break;
                ++right;
                ++made;
                print(next);
            }
            fGuesses += guesses.size();
            fRight += right;
            fDrafter.learn(guesses.size(), right);
        }
        if (!keep_first(sure + right)) result = Failed;
        if (result != Done) break;
    }
    fHistory.insert(fHistory.end(), fClosing.begin(), fClosing.end());
    fMade += made;
    const double seconds = std::chrono::duration<double>(Clock::now() - begin).count();
    const std::string rest = fCleaner.end();
    fputs(rest.c_str(), stdout);
    putchar('\n');
    if (!room) fputs("pie-llm: the conversation is too long\n", stderr);
    if (made == kLongestAnswer && !llama_vocab_is_eog(fVocab, next)) fputs("pie-llm: the answer was cut off\n", stderr);
    if (isatty(STDERR_FILENO) != 0 && made != 0) fprintf(stderr, "[%zu tokens, %.1f per second]\n", made, double(made) / seconds);
    return result != Failed;
}

bool
number(const char *text, int *value)
{
    char *end;
    errno = 0;
    const long got = strtol(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || got < 1 || got > 64) return false;
    *value = int(got);
    return true;
}

}

int
main(int argc, char **argv)
{
    Options options;
    int at = 1;
    bool good = true;
    for (; at < argc && argv[at][0] == '-'; ++at) {
        const std::string option = argv[at];
        if (option == "--greedy") options.greedy = true;
        else if (option == "--no-drafts") options.drafts = false;
        else if (option == "--statistics") options.statistics = true;
        else good = good && option.compare(0, 10, "--threads=") == 0 && number(argv[at] + 10, &options.threads);
    }
    if (!good || argc - at != 2) {
        fputs("usage: chat [--greedy] [--no-drafts] [--statistics] [--threads=N] MODEL TITLE\n", stderr);
        return 64;
    }
    /* The pipe must not become the input. */
    for (int file = 0; file != 3; ++file)
        if (fcntl(file, F_GETFD) < 0 && open("/dev/null", O_RDWR) != file) return 1;
    if (pipe(gWake) != 0 || fcntl(gWake[0], F_SETFL, O_NONBLOCK) != 0 || fcntl(gWake[1], F_SETFL, O_NONBLOCK) != 0) {
        perror("pie-llm");
        return 1;
    }
    Chat chat;
    if (!chat.open(argv[at], options)) {
        fputs("pie-llm: the model does not load\n", stderr);
        return 1;
    }
    struct sigaction action = {};
    action.sa_handler = stop;
    sigemptyset(&action.sa_mask);
    sigaction(SIGINT, &action, nullptr);
    const bool terminal = isatty(STDIN_FILENO) != 0 && isatty(STDERR_FILENO) != 0;
    if (terminal)
        fprintf(stderr, "%s on the %s. Ctrl-C stops an answer. Ctrl-D ends.\n", argv[at + 1], chat.on_npu() ? "NPU" : "CPU");
    Input input;
    for (;;) {
        if (terminal) fputs("\n> ", stderr);
        std::string line;
        const Input::Result result = input.line(&line);
        if (result == Input::Failed) {
            perror("pie-llm: input");
            return 1;
        }
        if (result == Input::Interrupted && terminal) {
            clear_stop();
            fputs("\nCtrl-D ends.", stderr);
            continue;
        }
        if (result == Input::End || result == Input::Interrupted) break;
        if (result == Input::TooLong) fputs("pie-llm: this is too long\n", stderr);
        if (result == Input::TooLong || line.find_first_not_of(" \t\r") == std::string::npos) continue;
        if (!chat.answer(line)) {
            fputs("pie-llm: the model stopped working\n", stderr);
            return 1;
        }
        if (fflush(stdout) != 0 || ferror(stdout) != 0) {
            perror("pie-llm: output");
            return 1;
        }
        clear_stop();
    }
    if (terminal) fputc('\n', stderr);
    if (options.statistics) chat.statistics();
    return 0;
}
