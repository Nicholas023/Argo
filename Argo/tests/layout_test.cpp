#include "layout.hpp"
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using argo::BudgetExceeded;
using argo::Layout;

int checks = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) throw std::runtime_error(std::string("check failed: ") + what);
}
void checkEq(size_t got, size_t want, const char* what) {
    if (got == want) { ++checks; return; }
    throw std::runtime_error(std::string("check failed: ") + what + " (got " + std::to_string(got)
        + ", want " + std::to_string(want) + ")");
}
template <class E, class F> void expectThrow(F&& fn, const char* what) {
    ++checks;
    try { fn(); }
    catch (const E&) { return; }
    catch (const std::exception& e) {
        throw std::runtime_error(std::string("wrong exception for ") + what + ": " + e.what());
    }
    throw std::runtime_error(std::string("missing exception: ") + what);
}
std::string reportOf(const Layout& layout) {
    std::ostringstream out;
    layout.report(out);
    return out.str();
}

void test_basic_and_alignment() {
    Layout layout;
    layout.add("a", 300, 0, 1, 256);
    layout.add("b", 100, 0, 1, 512);
    layout.add("c", 128, 0, 1, 256);
    layout.add("d", 64, 0, 1, 64);
    layout.plan();
    checkEq(layout.offset("a"), 0, "first object offset");
    checkEq(layout.offset("b"), 512, "512-byte alignment leaves a padded gap");
    checkEq(layout.offset("c"), 768, "next 256-byte aligned offset");
    checkEq(layout.offset("d"), 640, "64-byte request reuses the best-fitting padding gap");
    checkEq(layout.bytes(), 896, "arena high-water mark is unchanged by padding-gap reuse");
    checkEq(layout.entry("a").alignment, 256, "entry exposes alignment");
    checkEq(layout.entry("b").end(), 612, "exclusive end");
    checkEq(layout.entry("d").end(), 704, "reused padding gap end");
    check(layout.offset("a") % 256 == 0 && layout.offset("b") % 512 == 0
        && layout.offset("c") % 256 == 0 && layout.offset("d") % 64 == 0, "offsets honor alignment");
    checkEq(layout.peakBytes(), 592, "live bytes at peak exclude alignment padding");
    checkEq(layout.peakStep(), 0, "first peak step");
    for (const auto& e : layout.entries()) check(e.reusedFrom.empty(), "fresh arena has no reuse source");
    const std::string report = reportOf(layout);
    check(report.find("layout bytes=896 peak=592 peak_step=0 budget=unlimited slack=unlimited\n") != std::string::npos,
        "report summary with unlimited budget");
    check(report.find("largest_live: a (300 bytes, steps 0..1)\n") != std::string::npos, "report largest live");
    check(report.find("name\tbytes\talignment\tfirst\tlast\toffset\tend\treuse\n") != std::string::npos,
        "report header");
    check(report.find("a\t300\t256\t0\t1\t0\t300\t-\n") != std::string::npos, "report first row");
    check(report.find("b\t100\t512\t0\t1\t512\t612\t-\n") != std::string::npos, "report padded row");
    check(report.find("d\t64\t64\t0\t1\t640\t704\t-\n") != std::string::npos, "report padding-gap reuse row");
}

void test_reuse_and_same_step_conflict() {
    Layout layout;
    layout.add("a", 1000, 2, 4);
    layout.add("b", 1000, 4, 5);
    layout.add("c", 1000, 5, 6);
    layout.add("d", 1000, 7, 8);
    layout.plan();
    checkEq(layout.offset("a"), 0, "a base");
    checkEq(layout.offset("b"), 1024, "same-step read/write objects cannot overlap");
    check(layout.entry("b").reusedFrom.empty(), "same-step object did not reuse");
    checkEq(layout.offset("c"), 0, "adjacent closed interval reuses a");
    check(layout.entry("c").reusedFrom.size() == 1 && layout.entry("c").reusedFrom[0] == "a", "c reuses a");
    checkEq(layout.entry("c").end(), 1000, "reused extent keeps its size");
    checkEq(layout.bytes(), 2024, "reuse does not grow the arena");
    checkEq(layout.peakBytes(), 2000, "a and b overlap at step 4");
    checkEq(layout.peakStep(), 4, "peak occurs at the contested step");
    checkEq(layout.offset("d"), 0, "later interval reuses the lowest released extent");
    check(layout.entry("d").reusedFrom.size() == 1 && layout.entry("d").reusedFrom[0] == "c",
        "reuse records the immediate previous tenant");
    checkEq(layout.bytes(), 2024, "later reuse keeps the arena size");
}

void test_alias_extends_lifetime() {
    Layout layout;
    layout.add("shared", 512, 0, 2, 256);
    layout.add("late", 128, 3, 3, 256);
    layout.plan();
    checkEq(layout.offset("shared"), 0, "shared base");
    checkEq(layout.offset("late"), 0, "without the alias late can reuse shared");
    checkEq(layout.bytes(), 512, "reuse total before alias extension");
    check(layout.entry("late").reusedFrom.size() == 1 && layout.entry("late").reusedFrom[0] == "shared",
        "late reports shared as reuse source");

    layout.add("shared", 512, 5, 6, 256);
    expectThrow<std::logic_error>([&] { layout.offset("shared"); }, "alias invalidates the old plan");
    layout.plan();
    const Layout::Entry& shared = layout.entry("shared");
    checkEq(shared.first, 0, "alias hull keeps earliest first step");
    checkEq(shared.last, 6, "alias hull extends to the latest last step");
    checkEq(shared.bytes, 512, "alias allocates one storage");
    checkEq(layout.offset("shared"), 0, "aliased storage offset");
    checkEq(layout.offset("late"), 512, "extended alias blocks reuse at the gap step");
    checkEq(layout.bytes(), 640, "alias extension grows arena by late buffer only");
    checkEq(layout.peakBytes(), 640, "alias counted once at peak");
    checkEq(layout.peakStep(), 3, "peak step after alias extension");
    const std::string report = reportOf(layout);
    check(report.find("largest_live: shared (512 bytes, steps 0..6)\n") != std::string::npos,
        "report documents alias hull");

    expectThrow<std::invalid_argument>([&] { layout.add("shared", 1024, 0, 2); }, "alias size mismatch");
    expectThrow<std::invalid_argument>([&] { layout.add("shared", 512, 0, 2, 512); }, "alias alignment mismatch");
    checkEq(layout.offset("late"), 512, "rejected add leaves the valid plan intact");
    layout.add("shared", 512, 7, 8, 256);
    expectThrow<std::logic_error>([&] { layout.offset("late"); }, "valid alias update requires replanning");
    layout.plan();
    checkEq(layout.entry("shared").last, 8, "second alias extends the hull again");
    checkEq(layout.offset("late"), 512, "replan preserves the conflict offset");
    checkEq(layout.bytes(), 640, "replan preserves arena size");

    Layout contiguous;
    contiguous.add("w", 1000, 0, 1);
    contiguous.add("w", 1000, 2, 3);
    contiguous.plan();
    check(contiguous.entries().size() == 1, "repeated name is one storage");
    checkEq(contiguous.entry("w").first, 0, "contiguous alias first");
    checkEq(contiguous.entry("w").last, 3, "contiguous alias last");
    checkEq(contiguous.offset("w"), 0, "contiguous alias offset");
    checkEq(contiguous.bytes(), 1000, "contiguous alias allocates once");
    checkEq(contiguous.peakBytes(), 1000, "contiguous alias counted once");
}

void test_holes_best_fit_and_budget() {
    Layout layout;
    layout.add("a", 256, 0, 1, 256);
    layout.add("b", 256, 0, 5, 256);
    layout.add("c", 512, 2, 2, 256);
    layout.add("d", 256, 3, 3, 256);
    layout.add("e", 512, 3, 3, 256);
    layout.add("f", 256, 3, 3, 256);
    layout.plan();
    checkEq(layout.offset("a"), 0, "hole fixture a");
    checkEq(layout.offset("b"), 256, "hole fixture b stays live");
    checkEq(layout.offset("c"), 512, "hole fixture c bumps while a is freed");
    checkEq(layout.offset("d"), 0, "best fit takes the exact small hole");
    check(layout.entry("d").reusedFrom.size() == 1 && layout.entry("d").reusedFrom[0] == "a", "d reuses a");
    checkEq(layout.offset("e"), 512, "next request fills the released c extent");
    check(layout.entry("e").reusedFrom.size() == 1 && layout.entry("e").reusedFrom[0] == "c", "e reuses c");
    checkEq(layout.offset("f"), 1024, "no fitting hole remains so f extends the arena");
    check(layout.entry("f").reusedFrom.empty(), "bump allocation has no reuse source");
    checkEq(layout.bytes(), 1280, "arena high-water mark");
    checkEq(layout.peakBytes(), 1280, "all four step-3 objects are live together");
    checkEq(layout.peakStep(), 3, "peak step with active holes");
    const std::string baseReport = reportOf(layout);
    check(baseReport.find("d\t256\t256\t3\t3\t0\t256\ta\n") != std::string::npos, "report reuse source a");
    check(baseReport.find("e\t512\t256\t3\t3\t512\t1024\tc\n") != std::string::npos, "report reuse source c");
    check(baseReport.find("f\t256\t256\t3\t3\t1024\t1280\t-\n") != std::string::npos, "report bump row");
    check(baseReport.find("budget=unlimited slack=unlimited\n") != std::string::npos, "zero budget is unlimited");

    bool caught = false;
    try { layout.plan(1000); }
    catch (const BudgetExceeded& e) {
        caught = true;
        checkEq(e.required(), 1280, "budget error required bytes");
        checkEq(e.budget(), 1000, "budget error budget");
        checkEq(e.peak(), 1280, "budget error peak live bytes");
        checkEq(static_cast<size_t>(e.peakStep()), 3, "budget error peak step");
        check(e.largest() == "e (512 bytes, steps 3..3)", "budget error largest live object");
        const std::string message = e.what();
        check(message.find("gap 280") != std::string::npos, "budget error gap");
        check(message.find("peak live 1280 bytes at step 3") != std::string::npos, "budget error message peak");
        check(message.find("largest live object at peak: e (512 bytes, steps 3..3)") != std::string::npos,
            "budget error message largest object");
    }
    check(caught, "BudgetExceeded thrown for insufficient budget");
    expectThrow<std::logic_error>([&] { layout.offset("a"); }, "failed plan leaves layout unplanned");

    layout.plan(1280);
    checkEq(layout.bytes(), 1280, "exact budget succeeds");
    check(reportOf(layout).find("budget=1280 slack=0\n") != std::string::npos, "exact budget report slack");
    layout.plan(2000);
    check(reportOf(layout).find("budget=2000 slack=720\n") != std::string::npos, "budget report slack");
    layout.plan(0);
    check(reportOf(layout) == baseReport, "zero-budget replan is deterministic");
    layout.plan(0);
    check(reportOf(layout) == baseReport, "repeated planning is deterministic");

    Layout twin;
    twin.add("a", 256, 0, 1, 256);
    twin.add("b", 256, 0, 5, 256);
    twin.add("c", 512, 2, 2, 256);
    twin.add("d", 256, 3, 3, 256);
    twin.add("e", 512, 3, 3, 256);
    twin.add("f", 256, 3, 3, 256);
    twin.plan();
    check(reportOf(twin) == baseReport, "independent identical inputs give identical layout");
}

void test_budget_uses_arena_not_peak() {
    Layout layout;
    layout.add("a", 300, 0, 0, 256);
    layout.add("b", 1000, 0, 0, 512);
    layout.plan();
    checkEq(layout.bytes(), 1512, "padded arena size");
    checkEq(layout.peakBytes(), 1300, "raw live bytes exclude padding");
    checkEq(layout.peakStep(), 0, "single-step peak");
    bool caught = false;
    try { layout.plan(1400); }
    catch (const BudgetExceeded& e) {
        caught = true;
        checkEq(e.required(), 1512, "fragmentation budget required bytes");
        checkEq(e.budget(), 1400, "fragmentation budget");
        checkEq(e.peak(), 1300, "fragmentation budget peak");
        check(e.largest() == "b (1000 bytes, steps 0..0)", "fragmentation largest live");
        const std::string message = e.what();
        check(message.find("gap 112") != std::string::npos, "fragmentation gap");
        check(message.find("peak live 1300 bytes at step 0") != std::string::npos,
            "budget check reports peak even when peak fits");
    }
    check(caught, "arena padding alone can exhaust the budget");
    layout.plan(1512);
    check(reportOf(layout).find("budget=1512 slack=0\n") != std::string::npos, "exact padded budget slack");
    layout.plan(2000);
    check(reportOf(layout).find("budget=2000 slack=488\n") != std::string::npos, "padded budget slack");
}

void test_invalid_inputs_and_unplanned_queries() {
    Layout layout;
    expectThrow<std::invalid_argument>([&] { layout.add("", 1, 0, 0); }, "empty name");
    expectThrow<std::invalid_argument>([&] { layout.add("a", 1, -1, 0); }, "negative first step");
    expectThrow<std::invalid_argument>([&] { layout.add("a", 1, 2, 1); }, "last before first");
    expectThrow<std::invalid_argument>([&] { layout.add("a", 1, 0, 0, 0); }, "zero alignment");
    expectThrow<std::invalid_argument>([&] { layout.add("a", 1, 0, 0, 3); }, "non-power-of-two alignment");
    expectThrow<std::invalid_argument>([&] { layout.add("a", 1, 0, 0, 192); }, "non-power-of-two 192 alignment");
    expectThrow<std::logic_error>([&] { layout.offset("a"); }, "offset before plan");
    expectThrow<std::logic_error>([&] { layout.bytes(); }, "bytes before plan");
    expectThrow<std::logic_error>([&] { layout.entry("a"); }, "entry before plan");
    expectThrow<std::logic_error>([&] { layout.entries(); }, "entries before plan");
    expectThrow<std::logic_error>([&] { layout.peakBytes(); }, "peak before plan");
    expectThrow<std::logic_error>([&] { layout.peakStep(); }, "peak step before plan");
    expectThrow<std::logic_error>([&] { std::ostringstream out; layout.report(out); }, "report before plan");

    layout.add("a", 10, 0, 0);
    layout.add("zero", 0, 1, 1, 256);
    layout.plan();
    checkEq(layout.offset("a"), 0, "small object still starts at zero");
    checkEq(layout.offset("zero"), 0, "zero-byte object has offset zero");
    checkEq(layout.bytes(), 10, "zero-byte object consumes no arena bytes");
    checkEq(layout.peakBytes(), 10, "zero-byte object contributes no live bytes");
    checkEq(layout.peakStep(), 0, "zero-byte object does not create a peak step");
    check(layout.entries().size() == 2, "zero-byte object is registered");
    check(layout.entry("zero").placed, "zero-byte object is marked placed");
    checkEq(layout.entry("zero").end(), 0, "zero-byte object end");
    check(reportOf(layout).find("zero\t0\t256\t1\t1\t0\t0\t-\n") != std::string::npos, "zero-byte report row");
    expectThrow<std::out_of_range>([&] { layout.offset("missing"); }, "unknown offset name");
    expectThrow<std::out_of_range>([&] { layout.entry("missing"); }, "unknown entry name");
    expectThrow<std::invalid_argument>([&] { layout.add("a", 11, 0, 0); }, "conflicting original add");
    expectThrow<std::invalid_argument>([&] { layout.add("zero", 1, 1, 1); }, "zero to positive alias mismatch");
}

void test_overflow() {
    const size_t maximum = std::numeric_limits<size_t>::max();
    {
        Layout layout;
        layout.add("huge", maximum, 0, 0, 256);
        layout.plan();
        checkEq(layout.offset("huge"), 0, "maximum-sized object starts at zero");
        checkEq(layout.bytes(), maximum, "maximum-sized object fits the address space");
        checkEq(layout.entry("huge").end(), maximum, "maximum exclusive end");
        checkEq(layout.peakBytes(), maximum, "maximum-sized object peak");
        layout.plan(maximum);
        checkEq(layout.bytes(), maximum, "maximum budget accepts maximum arena");
    }
    {
        Layout layout;
        layout.add("huge", maximum, 0, 5, 256);
        layout.add("next", 1, 1, 1, 1);
        expectThrow<std::overflow_error>([&] { layout.plan(); }, "placing past the address space overflows");
        expectThrow<std::logic_error>([&] { layout.offset("huge"); }, "overflow leaves layout unplanned");
    }
    {
        Layout layout;
        layout.add("almost", maximum - 10, 0, 0, 1);
        layout.add("aligned", 1, 0, 0, 16);
        expectThrow<std::overflow_error>([&] { layout.plan(); }, "alignment rounding past the address space overflows");
    }
    {
        Layout layout;
        layout.add("almost", maximum - 254, 0, 0, 256);
        layout.add("aligned", 1, 0, 0, 256);
        expectThrow<std::overflow_error>([&] { layout.plan(); }, "256-byte alignment rounding overflows");
    }
}

void test_reuse_sources_multiple_and_transitive() {
    Layout layout;
    layout.add("a", 256, 0, 0, 256);
    layout.add("b", 512, 0, 0, 256);
    layout.add("c", 768, 1, 1, 256);
    layout.add("d", 768, 2, 2, 256);
    layout.plan();
    checkEq(layout.offset("c"), 0, "c reuses both coalesced extents");
    check(layout.entry("c").reusedFrom.size() == 2 && layout.entry("c").reusedFrom[0] == "a"
        && layout.entry("c").reusedFrom[1] == "b", "reuse sources keep address order");
    checkEq(layout.offset("d"), 0, "d reuses the same extent after c");
    check(layout.entry("d").reusedFrom.size() == 1 && layout.entry("d").reusedFrom[0] == "c",
        "reuse source is the immediate prior tenant");
    checkEq(layout.bytes(), 768, "reuse keeps the high-water mark");
    const std::string report = reportOf(layout);
    check(report.find("c\t768\t256\t1\t1\t0\t768\ta,b\n") != std::string::npos, "report lists both sources");
    check(report.find("d\t768\t256\t2\t2\t0\t768\tc\n") != std::string::npos, "report lists immediate source");
}

void test_randomized_invariants() {
    uint64_t state = 0x9e3779b97f4a7c15ULL;
    auto next = [&]() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return state ^ (state >> 29);
    };
    struct Request { std::string name; size_t bytes; int first, last; size_t alignment, offset; };
    for (int round = 0; round < 200; ++round) {
        Layout layout;
        std::vector<Request> requests;
        const int count = 1 + int(next() % 40);
        int maxLast = 0;
        for (int i = 0; i < count; ++i) {
            Request r;
            r.name = "o" + std::to_string(i);
            r.bytes = (next() % 7 == 0) ? 0 : size_t(1 + next() % 5000);
            r.first = int(next() % 24);
            r.last = r.first + int(next() % 12);
            r.alignment = size_t(1) << (next() % 11);
            layout.add(r.name, r.bytes, r.first, r.last, r.alignment);
            if (r.last > maxLast) maxLast = r.last;
            requests.push_back(r);
        }
        layout.plan();
        const size_t arena = layout.bytes();
        size_t highestEnd = 0;
        for (Request& r : requests) {
            r.offset = layout.offset(r.name);
            check(layout.entry(r.name).placed, "random object placed");
            if (r.bytes == 0) {
                checkEq(r.offset, 0, "random zero-byte offset");
                continue;
            }
            check(r.offset % r.alignment == 0, "random offset honors alignment");
            check(r.offset + r.bytes >= r.offset, "random object end does not wrap");
            check(r.offset + r.bytes <= arena, "random object lies inside arena");
            if (r.offset + r.bytes > highestEnd) highestEnd = r.offset + r.bytes;
        }
        checkEq(arena, highestEnd, "random arena equals highest object end");
        size_t expectedPeak = 0;
        int expectedStep = -1;
        for (int step = 0; step <= maxLast; ++step) {
            size_t live = 0;
            for (const Request& r : requests)
                if (r.first <= step && step <= r.last) live += r.bytes;
            if (live > expectedPeak) { expectedPeak = live; expectedStep = step; }
        }
        checkEq(layout.peakBytes(), expectedPeak, "random peak matches direct sweep");
        check(layout.peakStep() == expectedStep, "random peak step matches direct sweep");
        for (size_t i = 0; i < requests.size(); ++i) {
            const Request& a = requests[i];
            if (a.bytes == 0) continue;
            for (size_t j = i + 1; j < requests.size(); ++j) {
                const Request& b = requests[j];
                if (b.bytes == 0) continue;
                const bool timeOverlap = !(a.last < b.first || b.last < a.first);
                const bool spaceOverlap = !(a.offset + a.bytes <= b.offset || b.offset + b.bytes <= a.offset);
                check(!(timeOverlap && spaceOverlap), "random live objects never overlap in memory");
            }
        }
        const std::string report = reportOf(layout);
        layout.plan();
        check(reportOf(layout) == report, "random replan is deterministic");
        if (arena > 0) {
            expectThrow<BudgetExceeded>([&] { layout.plan(arena - 1); }, "random under-budget plan fails");
            layout.plan();
            check(reportOf(layout) == report, "random recovery after budget failure is deterministic");
        }
    }
}

// The following descriptors mirror wish::Shape and the pointer arithmetic in
// wish::Stack (Argo/src/model.hpp, Argo/src/model.cu) without CUDA headers.
struct LegacyShape {
    int T = 0, C = 0, H = 0, L = 0;
    size_t parameters() const { return size_t(512 + T) * C + size_t(L) * 12 * C * C; }
    size_t hidden() const { return size_t(T) * C; }
    size_t scores() const { return size_t(H) * T * T; }
    size_t layer() const { return 16 * hidden() + scores(); }
    size_t tape() const { return size_t(L) * layer() + 2 * hidden() + size_t(T) * 256; }
    size_t scratch() const { return 9 * hidden() + scores() + size_t(T) * 256; }
    size_t blocks() const { return (parameters() + 1023) / 1024; }
    size_t bytes(bool adam) const {
        return parameters() * (adam ? 13 : 7) + (tape() + scratch()) * 2
            + size_t(T) + 1 + (size_t(T) + blocks() + 2) * 4;
    }
};

void test_legacy_model_layout() {
    const LegacyShape shapes[] = {
        {64, 64, 2, 2},
        {16, 96, 3, 2},
        {128, 256, 4, 8},
        {256, 768, 12, 17},
        {512, 1024, 32, 32},
    };
    for (const LegacyShape& s : shapes) {
        const size_t n = s.hidden(), scores = s.scores(), layer = s.layer();
        auto name = [](int layerId, const char* part) {
            return std::string("tape.l") + std::to_string(layerId) + "." + part;
        };
        struct Expected { std::string name; size_t elems; size_t offsetElems; };
        std::vector<Expected> expected;
        Layout tape;
        auto addTape = [&](const std::string& storage, size_t elems, size_t oldOffsetElems) {
            checkEq((elems * 2) % 256, 0, "legacy tape sub-buffer size is a multiple of 256 bytes");
            tape.add(storage, elems * 2, 0, 1, 256);
            expected.push_back({storage, elems, oldOffsetElems});
        };
        // Address order produced by wish::Model::forward and the Stack::block formulas.
        addTape(name(0, "x"), n, 0);
        for (int l = 0; l < s.L; ++l) {
            const size_t base = size_t(l) * layer;
            addTape(name(l, "norm"), n, base + n);
            addTape(name(l, "qkv"), 3 * n, base + 2 * n);
            addTape(name(l, "prob"), scores, base + 5 * n);
            addTape(name(l, "attn"), n, base + 5 * n + scores);
            addTape(name(l, "skip"), n, base + 6 * n + scores);
            addTape(name(l, "norm2"), n, base + 7 * n + scores);
            addTape(name(l, "fc"), 4 * n, base + 8 * n + scores);
            addTape(name(l, "act"), 4 * n, base + 12 * n + scores);
            addTape(name(l + 1, "x"), n, size_t(l + 1) * layer);
        }
        addTape("tape.final.norm", n, size_t(s.L) * layer + n);
        addTape("tape.logits", size_t(s.T) * 256, size_t(s.L) * layer + 2 * n);
        tape.plan();
        checkEq(tape.bytes(), s.tape() * 2, "legacy tape total bytes preserved");
        checkEq(tape.entries().size(), expected.size(), "all legacy tape regions registered");
        for (const Expected& e : expected) {
            checkEq(tape.offset(e.name), e.offsetElems * 2, ("legacy tape offset " + e.name).c_str());
            checkEq(tape.entry(e.name).bytes, e.elems * 2, ("legacy tape size " + e.name).c_str());
            check(tape.offset(e.name) % 256 == 0, "legacy tape offset stays 256-byte aligned");
            check(tape.entry(e.name).reusedFrom.empty(), "conservative whole-step liveness has no reuse");
        }
        checkEq(tape.peakBytes(), s.tape() * 2, "all legacy tape regions live preserve the old peak");

        Layout scratch;
        struct ScratchExpected { std::string name; size_t elems; size_t offsetElems; };
        const ScratchExpected oldScratch[] = {
            {"scratch.dy", n, 0},
            {"scratch.u", 4 * n, n},
            {"scratch.v", 4 * n, 5 * n},
            {"scratch.dp", scores, 9 * n},
            {"scratch.dlogits", size_t(s.T) * 256, 9 * n + scores},
        };
        for (const ScratchExpected& e : oldScratch) {
            checkEq((e.elems * 2) % 256, 0, "legacy scratch sub-buffer size is a multiple of 256 bytes");
            scratch.add(e.name, e.elems * 2, 0, 1, 256);
        }
        scratch.plan();
        checkEq(scratch.bytes(), s.scratch() * 2, "legacy scratch total bytes preserved");
        for (const ScratchExpected& e : oldScratch) {
            checkEq(scratch.offset(e.name), e.offsetElems * 2, ("legacy scratch offset " + e.name).c_str());
            checkEq(scratch.entry(e.name).bytes, e.elems * 2, ("legacy scratch size " + e.name).c_str());
        }
        checkEq(scratch.peakBytes(), s.scratch() * 2, "legacy scratch peak preserved");

        for (bool adam : {false, true}) {
            Layout mem;
            std::vector<std::pair<std::string, size_t>> buffers;
            auto addBuffer = [&](const std::string& storage, size_t bytes) {
                mem.add(storage, bytes, 0, 2, 256);
                buffers.push_back({storage, bytes});
            };
            addBuffer("w", s.parameters() * 2);
            addBuffer("g", s.parameters() * 2);
            addBuffer("residual", s.parameters());
            if (adam) {
                addBuffer("first", s.parameters() * 4);
                addBuffer("second", s.parameters() * 4);
            } else {
                addBuffer("packed", s.parameters() * 2);
            }
            addBuffer("ids", size_t(s.T) + 1);
            addBuffer("losses", size_t(s.T) * 4);
            addBuffer("partial", s.blocks() * 4);
            addBuffer("sum", 8);
            mem.plan();
            size_t expectedOffset = 0, residentBytes = 0;
            for (const auto& b : buffers) {
                expectedOffset = (expectedOffset + 255) & ~size_t(255);
                checkEq(mem.offset(b.first), expectedOffset, ("legacy resident offset " + b.first).c_str());
                checkEq(mem.entry(b.first).bytes, b.second, ("legacy resident size " + b.first).c_str());
                expectedOffset += b.second;
                residentBytes += b.second;
            }
            checkEq(mem.bytes(), expectedOffset, "legacy resident packing high-water mark");
            checkEq(residentBytes + (s.tape() + s.scratch()) * 2, s.bytes(adam),
                "legacy descriptors account for Shape::bytes");
            check(mem.bytes() + (s.tape() + s.scratch()) * 2 >= s.bytes(adam),
                "planned resident and activation bytes cover the legacy allocation size");
            checkEq(mem.peakBytes(), residentBytes, "resident storages are live for the whole cycle");
            checkEq(mem.offset("w"), 0, "legacy weight storage starts at zero");
            check(mem.offset("g") >= mem.entry("w").end(), "legacy gradient storage is disjoint from weights");
            check(mem.offset("residual") >= mem.entry("g").end(), "legacy residual storage is disjoint");
        }
    }
}

} // namespace

int main() {
    try {
        test_basic_and_alignment();
        test_reuse_and_same_step_conflict();
        test_alias_extends_lifetime();
        test_holes_best_fit_and_budget();
        test_budget_uses_arena_not_peak();
        test_invalid_inputs_and_unplanned_queries();
        test_overflow();
        test_reuse_sources_multiple_and_transitive();
        test_randomized_invariants();
        test_legacy_model_layout();
        std::cout << "layout_test: " << checks << " checks passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "layout_test: FAILED after " << checks << " checks: " << e.what() << "\n";
        return 1;
    }
}
