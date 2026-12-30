#pragma once
#include <algorithm>
#include <cstddef>
#include <functional>
#include <limits>
#include <map>
#include <ostream>
#include <queue>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace argo {

// Thrown when the planned arena exceeds a non-zero budget.
class BudgetExceeded : public std::runtime_error {
    size_t required_ = 0, budget_ = 0, peak_ = 0;
    int peakStep_ = -1;
    std::string largest_;
public:
    BudgetExceeded(size_t required, size_t budget, size_t peak, int peakStep,
                   std::string largest, const std::string& message)
        : std::runtime_error(message), required_(required), budget_(budget),
          peak_(peak), peakStep_(peakStep), largest_(std::move(largest)) {}
    size_t required() const noexcept { return required_; }
    size_t budget() const noexcept { return budget_; }
    size_t peak() const noexcept { return peak_; }
    int peakStep() const noexcept { return peakStep_; }
    const std::string& largest() const noexcept { return largest_; }
};

// Offline static memory planner. add() declares a storage object with a closed
// [first, last] step interval; repeated add() with the same name aliases one
// underlying storage and extends its live interval (size and alignment must
// agree). plan() assigns non-overlapping aligned offsets by first use, reusing
// released holes best-fit. A zero budget is unlimited. All methods are CPU-only.
//
//   - add() throws std::invalid_argument for bad names, intervals or alignment.
//   - Zero-byte requests occupy no arena space and report offset 0.
//   - plan() throws std::overflow_error if address arithmetic would wrap, and
//     BudgetExceeded if the arena exceeds a non-zero budget; a failed plan
//     leaves the layout unplanned.
//   - Queries throw std::logic_error before a successful plan and
//     std::out_of_range for an unknown name.
//   - report() is deterministic TSV with offsets, liveness and reuse sources.
class Layout {
public:
    struct Entry {
        std::string name;
        size_t bytes = 0;
        int first = 0, last = 0;
        size_t alignment = 0;
        size_t offset = 0;
        bool placed = false;
        std::vector<std::string> reusedFrom;  // immediate prior occupants, by address
        size_t end() const { return offset + bytes; }
    };

    void add(const std::string& name, size_t bytes, int first, int last, size_t alignment = 256) {
        if (name.empty()) throw std::invalid_argument("Layout storage name must not be empty");
        if (first < 0) throw std::invalid_argument("Layout interval for '" + name + "' starts before step 0");
        if (last < first) throw std::invalid_argument("Layout interval for '" + name + "' has last < first");
        if (alignment == 0 || (alignment & (alignment - 1)) != 0)
            throw std::invalid_argument("Layout alignment for '" + name + "' must be a power of two");
        auto found = index_.find(name);
        if (found != index_.end()) {
            Entry& e = entries_[found->second];
            if (e.bytes != bytes || e.alignment != alignment)
                throw std::invalid_argument("Layout storage '" + name + "' was re-added with a different size or alignment");
            planned_ = false;
            if (first < e.first) e.first = first;
            if (last > e.last) e.last = last;
            return;
        }
        size_t id = entries_.size();
        Entry e;
        e.name = name;
        e.bytes = bytes;
        e.first = first;
        e.last = last;
        e.alignment = alignment;
        entries_.push_back(std::move(e));
        index_.emplace(name, id);
        planned_ = false;
    }

    void plan(size_t budget = 0);

    size_t offset(const std::string& name) const {
        return entry(name).offset;
    }

    size_t bytes() const {
        requirePlan();
        return high_;
    }

    void report(std::ostream& out) const {
        requirePlan();
        out << "layout bytes=" << high_ << " peak=" << peak_ << " peak_step=" << peakStep_;
        if (budget_ == 0) out << " budget=unlimited slack=unlimited\n";
        else out << " budget=" << budget_ << " slack=" << (budget_ - high_) << "\n";
        out << "largest_live: " << largestAtPeak() << "\n";
        out << "name\tbytes\talignment\tfirst\tlast\toffset\tend\treuse\n";
        for (size_t id : order_) {
            const Entry& e = entries_[id];
            out << e.name << '\t' << e.bytes << '\t' << e.alignment << '\t'
                << e.first << '\t' << e.last << '\t' << e.offset << '\t' << (e.offset + e.bytes) << '\t';
            if (e.reusedFrom.empty()) out << '-';
            else for (size_t i = 0; i < e.reusedFrom.size(); ++i) {
                if (i) out << ',';
                out << e.reusedFrom[i];
            }
            out << '\n';
        }
    }

    const Entry& entry(const std::string& name) const {
        requirePlan();
        auto it = index_.find(name);
        if (it == index_.end()) throw std::out_of_range("Unknown layout storage: " + name);
        return entries_[it->second];
    }

    const std::vector<Entry>& entries() const {
        requirePlan();
        return entries_;
    }

    size_t peakBytes() const {
        requirePlan();
        return peak_;
    }

    int peakStep() const {
        requirePlan();
        return peakStep_;
    }

private:
    std::vector<Entry> entries_;
    std::map<std::string, size_t> index_;
    std::vector<size_t> order_;
    std::map<size_t, size_t> free_;
    std::map<size_t, std::string> owners_;  // last tenant of each address range
    size_t high_ = 0, peak_ = 0, budget_ = 0;
    int peakStep_ = -1;
    bool planned_ = false;

    void requirePlan() const {
        if (!planned_) throw std::logic_error("Layout has not been planned");
    }

    static size_t checkedAdd(size_t a, size_t b, const std::string& what) {
        if (b > (std::numeric_limits<size_t>::max)() - a)
            throw std::overflow_error("Layout overflow: " + what);
        return a + b;
    }

    static bool alignUp(size_t value, size_t alignment, size_t& out) {
        const size_t mask = alignment - 1;
        if (value > (std::numeric_limits<size_t>::max)() - mask) return false;
        out = (value + mask) & ~mask;
        return true;
    }

    void addFree(size_t start, size_t end) {
        if (start >= end) return;
        auto it = free_.lower_bound(start);
        if (it != free_.begin()) {
            auto prev = std::prev(it);
            if (prev->second >= start) {
                start = prev->first;
                if (prev->second > end) end = prev->second;
                it = free_.erase(prev);
            }
        }
        while (it != free_.end() && it->first <= end) {
            if (it->second > end) end = it->second;
            it = free_.erase(it);
        }
        free_.emplace(start, end);
    }

    std::vector<std::string> claim(size_t start, size_t end, const std::string& name) {
        std::vector<std::string> reused;
        if (start == end) return reused;
        if (owners_.empty()) owners_.emplace(0, std::string());
        auto split = [&](size_t pos) {
            auto next = owners_.lower_bound(pos);
            if (next != owners_.end() && next->first == pos) return;
            if (next == owners_.begin()) {
                owners_.emplace(pos, std::string());
                return;
            }
            std::string who = std::prev(next)->second;
            owners_.emplace_hint(next, pos, std::move(who));
        };
        split(start);
        split(end);
        auto first = owners_.find(start);
        auto last = owners_.find(end);
        for (auto it = first; it != last; ++it) {
            const std::string& who = it->second;
            if (who.empty()) continue;
            if (std::find(reused.begin(), reused.end(), who) == reused.end()) reused.push_back(who);
        }
        auto it = std::next(first);
        while (it != last) it = owners_.erase(it);
        first->second = name;
        return reused;
    }

    size_t allocate(const Entry& e) {
        bool found = false;
        size_t bestStart = 0, bestHoleStart = 0, bestHoleEnd = 0, bestWaste = 0;
        for (const auto& hole : free_) {
            size_t start = 0;
            if (!alignUp(hole.first, e.alignment, start)) continue;
            if (start > hole.second || e.bytes > hole.second - start) continue;
            const size_t waste = (hole.second - hole.first) - e.bytes;
            if (!found || waste < bestWaste || (waste == bestWaste && start < bestStart)) {
                found = true;
                bestStart = start;
                bestHoleStart = hole.first;
                bestHoleEnd = hole.second;
                bestWaste = waste;
            }
        }
        if (found) {
            free_.erase(bestHoleStart);
            addFree(bestHoleStart, bestStart);
            addFree(bestStart + e.bytes, bestHoleEnd);
            return bestStart;
        }
        size_t start = 0;
        if (!alignUp(high_, e.alignment, start))
            throw std::overflow_error("Layout overflow while aligning '" + e.name + "'");
        if (start > high_) addFree(high_, start);
        if (e.bytes > (std::numeric_limits<size_t>::max)() - start)
            throw std::overflow_error("Layout overflow while placing '" + e.name + "'");
        high_ = start + e.bytes;
        return start;
    }

    void release(const Entry& e) {
        if (e.bytes == 0) return;
        addFree(e.offset, e.offset + e.bytes);
    }

    void computePeak() {
        struct Event { int step; size_t bytes; bool starts; };
        std::vector<Event> events;
        events.reserve(entries_.size() * 2);
        for (const Entry& e : entries_) {
            if (e.bytes == 0) continue;
            events.push_back({e.first, e.bytes, true});
            events.push_back({e.last, e.bytes, false});
        }
        std::sort(events.begin(), events.end(), [](const Event& a, const Event& b) {
            return a.step < b.step;
        });
        size_t live = 0;
        peak_ = 0;
        peakStep_ = -1;
        for (size_t i = 0; i < events.size();) {
            size_t j = i;
            const int step = events[i].step;
            while (j < events.size() && events[j].step == step) ++j;
            for (size_t k = i; k < j; ++k)
                if (events[k].starts) live = checkedAdd(live, events[k].bytes, "peak live bytes");
            if (live > peak_) {
                peak_ = live;
                peakStep_ = step;
            }
            for (size_t k = i; k < j; ++k)
                if (!events[k].starts) live -= events[k].bytes;
            i = j;
        }
    }

    std::string largestAtPeak() const {
        const Entry* best = nullptr;
        if (peakStep_ >= 0) {
            for (const Entry& e : entries_) {
                if (e.bytes == 0 || e.first > peakStep_ || peakStep_ > e.last) continue;
                if (!best || e.bytes > best->bytes) best = &e;
            }
        }
        if (!best) return "none";
        return best->name + " (" + std::to_string(best->bytes) + " bytes, steps "
            + std::to_string(best->first) + ".." + std::to_string(best->last) + ")";
    }
};

inline void Layout::plan(size_t budget) {
    planned_ = false;
    order_.clear();
    free_.clear();
    owners_.clear();
    high_ = 0;
    peak_ = 0;
    peakStep_ = -1;
    budget_ = budget;
    for (Entry& e : entries_) {
        e.offset = 0;
        e.placed = false;
        e.reusedFrom.clear();
    }
    const size_t n = entries_.size();
    order_.resize(n);
    for (size_t i = 0; i < n; ++i) order_[i] = i;
    std::stable_sort(order_.begin(), order_.end(), [&](size_t a, size_t b) {
        return entries_[a].first < entries_[b].first;
    });
    using Expiry = std::pair<int, size_t>;
    std::priority_queue<Expiry, std::vector<Expiry>, std::greater<Expiry>> expiries;
    for (size_t id : order_) {
        Entry& e = entries_[id];
        while (!expiries.empty() && expiries.top().first < e.first) {
            const size_t old = expiries.top().second;
            expiries.pop();
            release(entries_[old]);
        }
        e.offset = 0;
        e.placed = true;
        if (e.bytes == 0) continue;
        e.offset = allocate(e);
        e.reusedFrom = claim(e.offset, e.offset + e.bytes, e.name);
        expiries.emplace(e.last, id);
    }
    computePeak();
    if (budget != 0 && high_ > budget) {
        const std::string largest = largestAtPeak();
        const std::string message = "Layout exceeds budget: requires " + std::to_string(high_)
            + " bytes, budget " + std::to_string(budget) + ", gap " + std::to_string(high_ - budget)
            + "; peak live " + std::to_string(peak_) + " bytes at step " + std::to_string(peakStep_)
            + "; largest live object at peak: " + largest;
        throw BudgetExceeded(high_, budget, peak_, peakStep_, largest, message);
    }
    planned_ = true;
}

} // namespace argo
