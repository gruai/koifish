/**
 *  SPDX-FileCopyrightText: 2018-2026 Yingshi Chen <gsp.cys@gmail.com>
 *  SPDX-License-Identifier: MIT
 *
 *  \brief GRUSOFT TEMPLATE	- some obj & functions on STL
 *  \author Yingshi Chen
 */

#pragma once
#include <assert.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>

#include <algorithm>
#include <chrono>
#include <complex>
#include <cstring>
#include <exception>
#include <map>
#include <memory>  //for shared_ptr
#include <random>
#include <string>
#include <typeinfo>
#include <vector>
using namespace std;

using CSTRING = const std::string;
using IntFloat = std::pair<int, float>;

#ifdef WIN32
#define G_INT_64 __int64
// typedef __int64 INT_63;
#if !defined(_G_INT64_)
typedef int INT_63;
#else
typedef __int64 INT_63;
#endif
#else
#if !defined(_G_INT64_)
#define INT_63 int
#else
#define INT_63 long long
#endif
// #define G_INT_64  long long
#endif

inline void _inline_check_(bool cond, const char* expr, const char* file, int line) {
    if (!cond) {
        throw std::runtime_error(std::string("CHECK failed: ") + expr + " at " + file + ":" + std::to_string(line));
    }
}
#define CHECK_(expr) _inline_check_((expr), #expr, __FILE__, __LINE__)

// #define CHECK_(err)                                                                        \
//     do {                                                                                   \
//         bool err_ = (err);                                                                 \
//         if (err_ != true) {                                                                \
//             fprintf(stderr, "!!! %s error %d at %s:%d\n", #err, err_, __FILE__, __LINE__); \
//             throw std::runtime_error("CHECK_ failed");                                     \
//         }                                                                                  \
//     } while (0)

// Lite macro like REQUIRE of CATCH2
#define NEED_(expr)                                                           \
    do {                                                                      \
        if (!(expr)) {                                                        \
            std::cerr << "FAIL: " << #expr << " (line " << __LINE__ << ")\n"; \
            std::terminate();                                                 \
        }                                                                     \
    } while (0)

class GST_Object {
   public:
    string name;
    virtual string ToString(int format = 0x0) { return name; }
};

template <typename T>
T FIX_TO(T X0, T dx) {
    int n = (int)std::round(X0 / dx);
    T X1  = n * dx;
    assert(fabs(X1 - X0) <= dx / 2);
    return X1;
}

// Prefer a struct when you can. It may involve some overhead, but is definitely easier for maintenance.
/*
    64-bit ID + double weight
*/
struct N64w {
    INT_63 id = -1;
    double w  = 0;
    N64w() {}
    N64w(INT_63 id_, double w_) : id(id_), w(w_) {}
};

template <typename T>
std::string G_STR(const T& x, int MostChar = -1) {
    std::stringstream ss;
    ss << x;
    return ss.str();
}

template <>
inline std::string G_STR<vector<string>>(const vector<string>& words, int MostChar) {
    std::stringstream ss;
    ss << "{";
    for (auto x : words) ss << x << ", ";
    ss << "}";
    std::string content = ss.str();
    if (MostChar > 0 && content.length() > MostChar) {
        return content.substr(0, MostChar);
    }
    return content;
}

template <typename T>
T G_S2T_(const string& s, T init) {
    std::stringstream ss(s);
    T x = init;
    ss >> x;
    return x;
}

template <typename T>
void G_S2TTT_(const string& str_, vector<T>& nums, const char* seps = " ,:;{}()\t=", int flag = 0x0) {
    nums.clear();
    string str  = str_;
    char* token = strtok((char*)str.c_str(), seps);
    while (token != NULL) {
        if (typeid(T) == typeid(int)) {
            int nInt;
            if (sscanf(token, "%d", &nInt) == 1) {
                nums.push_back(nInt);
            }
        } else if (typeid(T) == typeid(double) || typeid(T) == typeid(float)) {
            double a;
            if (sscanf(token, "%lf", &a) == 1) {
                nums.push_back(a);
            }
        } else {
            throw "Str2Numbers is ...";
        }
        token = strtok(NULL, seps);
    }
}

template <typename T>
void G_SomeXat_(vector<int>& pos, const vector<T>& someX, const vector<T>& allX, int flag = 0x0) {
    for (T legend : someX) {
        for (int i = 0; i < allX.size(); i++) {
            if (legend != allX[i])
                continue;
            // arrV4X.push_back( make _ pair(allX[i],i) );
            pos.push_back(i);
        }
    }
}

// If string contains like "<|fim_prefix|>", "<|fim_middle|>", it would be encoded as specail tokens!
std::string inline G_rewrite_special_tokens(std::string text, int flag = 0x0) {
    std::string out;
    out.reserve(text.size());

    size_t i = 0, n = text.size();
    while (i < n) {
        if (i + 1 < n && text[i] == '<' && text[i + 1] == '|') {  // <|
            size_t j = i + 2;
            while (j < n && (std::isalnum(static_cast<unsigned char>(text[j])) || text[j] == '_')) {
                ++j;
            }
            if (j > i + 2 && j + 1 < n && text[j] == '|' && text[j + 1] == '>') {  // |>
                out += "<\xC2\xA6";
                out.append(text.substr(i + 2, j - (i + 2)));
                out += "\xC2\xA6>";
                i = j + 2;
                continue;
            }
        }
        out += text[i++];
    }
    return out;
}

// compare strings ignoring case
bool inline G_Aa(const std::string& A, const std::string& a) {
    if (A.size() != a.size())
        return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) != std::tolower(static_cast<unsigned char>(A[i]))) {
            return false;
        }
    }
    return true;
}

void inline G_Rtrim(std::string& s) {
    while (!s.empty() &&
           std::isspace(static_cast<unsigned char>(s.back()))) {
        s.pop_back();
    }
}

string inline G_prefix_(const string& title, const string& sep, int flag = 0x0) {
    string prefix     = "";
    size_t lastDotPos = title.find_last_of('.');
    if (lastDotPos != std::string::npos) {
        prefix = title.substr(0, lastDotPos);
    } else {
    }
    return prefix;
}

bool inline G_Has_(const int& id, const vector<int>& filter, bool isPick = true, int flag = 0x0) {
    for (auto v : filter) {
        if (v == id)
            return true;
    }
    return false;
}

bool inline G_Has_(const string& title, const vector<string>& values, bool case_sensitive = true, int flag = 0x0) {
    for (auto v : values) {
        if (case_sensitive) {
            if (title.find(v) != std::string::npos)
                return true;
        } else {
            string tCI = title, vCI = v;
            std::transform(tCI.begin(), tCI.end(), tCI.begin(), [](unsigned char c) { return std::tolower(c); });
            std::transform(vCI.begin(), vCI.end(), vCI.begin(), [](unsigned char c) { return std::tolower(c); });
            if (tCI.find(vCI) != std::string::npos)
                return true;
        }
    }
    return false;
}

inline int CLAMP(const int v, const int min, const int max) { return ((v < min) ? (min) : (v > max) ? (max) : v); }

inline size_t HASH_combine(size_t h1, size_t h2) { return h1 ^ (h2 << 1); }

template <typename T>
int G_ClosesTick(const T& x, const vector<T>& ticks, int flag = 0x0) {
    int i, nTick = ticks.size(), tick = -1;
    double dis = 0, dis_0 = DBL_MAX;
    for (i = 0; i < nTick; i++) {
        dis = abs(ticks[i] - x);
        if (dis < dis_0) {
            dis_0 = dis;
            tick  = i;
        }
    }
    return tick;
}

template <typename T>
void VALID_HANDLE(T* obj) {
    assert((obj) != nullptr && (obj)->isValid());
}

/*
http://stackoverflow.com/questions/15735035/why-dont-vectors-need-to-be-manually-freed
vector's destructor simply destroys every contained element, then deallocates its internal array.
But Destroying a plain pointer doesn't destroy what it points to!!!
*/
template <typename T>
void FREE_hVECT(vector<T*>& vecs) {
    for (T* t : vecs) delete t;
    vecs.clear();
}

template <typename T>
T* NEW_(size_t len, T a0) {
    T* arr = new T[len];
    for (int i = 0; i < len; i++) arr[i] = a0;
    return arr;
}

// delete[] array
template <typename T>
void FREE_a(T*& ptr) {
    if (ptr != nullptr) {
        delete[] ptr;
        ptr = nullptr;
    }
}
template <>
inline void FREE_a<void>(void*& ptr) {
    if (ptr != nullptr) {
        delete[] (char*)ptr;
        ptr = nullptr;
    }
}

// return lhs+rhs
template <typename T>
std::vector<T> GCAT(const std::vector<T>& lhs, const std::vector<T>& rhs) {
    if (lhs.empty())
        return rhs;
    if (rhs.empty())
        return lhs;
    std::vector<T> result{};
    result.reserve(lhs.size() + rhs.size());
    result.insert(result.cend(), lhs.cbegin(), lhs.cend());
    result.insert(result.cend(), rhs.cbegin(), rhs.cend());
    return result;
}

// lhs += rhs
template <typename T>
void GPLUS(std::vector<T>& lhs, const std::vector<T>& rhs) {
    std::vector<T> result = GCAT(lhs, rhs);
    lhs                   = result;
}

template <typename T>
bool isInRange(const T* inp, size_t nz, T t0, T t1) {
    for (size_t i = 0; i < nz; i++, inp++) {
        if (*inp < t0 || *inp > t1)
            return false;
    }
    return true;
}

// double a = fabs(arr[i]) !!!
template <typename T, typename tpFF>
void G_minmax(T* arr, tpFF dim, double& a_0, double& a_1, tpFF& nz) {
    nz  = 0;
    a_0 = DBL_MAX;
    a_1 = 0;
    assert(arr != nullptr);
    for (tpFF i = 0; i < dim; i++) {
        if (arr[i] != 0) {
            double a = fabs(arr[i]);
            a_0 = std::min(a_0, a), a_1 = std::max(a_1, a);
            nz++;
        }
    }
}

template <typename T, typename W>
struct COMPACT_GRAPH {
    typedef W WEIGHT;
    T nNode = 0, nEdge = 0;
    T *ptr = nullptr, *adj = nullptr;
    int* _tag = nullptr;  // the tag of each vertex(column)
    W *_wNode = nullptr, *_wEdge = nullptr;

    bool isWeighted() { return _wNode != nullptr || _wEdge != nullptr; }

    ~COMPACT_GRAPH() {
        FREE_a(ptr);
        FREE_a(adj);
        FREE_a(_tag);
        FREE_a(_wNode);
        FREE_a(_wEdge);
    }
};
typedef std::shared_ptr<COMPACT_GRAPH<int, float>> GRAPH_32;
typedef std::shared_ptr<COMPACT_GRAPH<INT_63, float>> GRAPH_64;
template <typename T, typename W>
struct WeightID {
    typedef W WEIGHT;
    T nMost = -1, N = -1;
    T* no      = nullptr;
    W* weights = nullptr;

    WeightID(T nM_, T* n_, W* w_) : nMost(nM_), no(n_), weights(w_) {}

    inline W operator[](const T pos) const { return weights[pos]; }

    void Set(T id, T n, W a) {
        assert(id >= 0 && id < nMost);
        no[id]      = n;
        weights[id] = a;
    }

    void Update(T id, T n, W a) {
        assert(id >= 0 && id < N);
        no[id] += n;
        weights[id] += a;
    }

    void MergeOnW(T id, W a, int flag = 0x0) {
        if (weights[id] == 0) {
            no[N++] = id;
        }
        weights[id] += a;
    }
};
struct COMPACT_I {
    INT_63 dim = 0, nSplit = 0, nMostSplit = 0;
    INT_63 *ptr = nullptr, *no = nullptr, *type = nullptr;
    COMPACT_I() {}
    COMPACT_I(INT_63 _dim, INT_63 _nMostS) : dim(_dim), nMostSplit(_nMostS) { Init(_dim, _nMostS); }
    virtual void Init(INT_63 _dim, INT_63 _nMostS, INT_63 flag = 0x0) {
        dim        = _dim;
        nMostSplit = _nMostS;
        nSplit     = 0;
        no         = new INT_63[dim];
        type       = new INT_63[dim]();
        ptr        = new INT_63[nMostSplit + 1]();
        ptr[0]     = 0;
        if (flag == 1) {
            nSplit = nMostSplit;
        }
    }
    virtual ~COMPACT_I() {
        FREE_a(ptr);
        FREE_a(no);
        FREE_a(type);
    }
    virtual void OnNZ(INT_63* nz) {
        ptr[0] = 0;
        for (INT_63 i = 0; i < nSplit; i++) {
            ptr[i + 1] = ptr[i] + nz[i];
            nz[i]      = ptr[i];
        }
    }
    INT_63 N(INT_63 i) {
        assert(i >= 0 && i < dim);
        return ptr[i + 1] - ptr[i];
    }
    const INT_63* NOs(INT_63 i) {
        assert(i >= 0 && i < dim);
        return no + ptr[i];
    }
    virtual bool isValid();
    virtual void Add(INT_63 start, INT_63 end, INT_63 flag = 0x0);
    virtual void Add(INT_63 N, INT_63* id, bool isAppend, INT_63 flag = 0x0);
    virtual void ToFile(const std::string& sPath, int flag);
    virtual void Dump(int flag = 0x0);
};

template <class T>
T base_name(T const& path, T const& delims = "/\\") {
    return path.substr(path.find_last_of(delims) + 1);
}
template <class T>
T remove_extension(T const& filename) {
    typename T::size_type const p(filename.find_last_of('.'));
    return p > 0 && p != T::npos ? filename.substr(0, p) : filename;
}

template <class T>
const char* CSTR(const std::vector<T>& arr, int flag = 0x0) {
    string info = "[";
    for (auto n : arr) {
        info += std::to_string(n);
        info += ",";
    }
    info += "]";
    return info.c_str();
}
template <>
inline const char* CSTR<std::string>(const std::vector<std::string>& arr, int flag) {
    string info = "[";
    for (auto n : arr) {
        info += n;
        info += ",";
    }
    info += "]";
    return info.c_str();
}

template <class T>
const char* CSTR(const T& obj, int flag = 0x0) {
    string suffix, prefix;
    string info = obj.__repr__(suffix, prefix, flag);
    return info.c_str();
}

template <class T>
const char* CSTR(const shared_ptr<T> obj, int flag = 0x0) {
    return CSTR(*obj, flag);
}

/* One-liner helper function to convert any range (like set) to vector
template<typename T>
std::vector<T> TO_VECTOR(const T& container) {
    return {container.begin(), container.end()};
}*/
// Or more generic version (works with any iterable range)
template <typename Iterable>
auto TO_VECTOR(const Iterable& iterable) {
    using ValueType = typename std::iterator_traits<decltype(iterable.begin())>::value_type;
    return std::vector<ValueType>(iterable.begin(), iterable.end());
}

//  A dict keep the insertion order
template <typename T>
class GST_Dict {
   public:
    bool at(const size_t idx, T& dst) const {
        if (idx >= _keys.size()) {
            return false;
        }

        if (!_m.count(_keys[idx])) {
            // This should not happen though.
            return false;
        }

        dst = _m.at(_keys[idx]);

        return true;
    }

    T at(const size_t idx) const {
        if (idx >= _keys.size()) {
            assert(0 && "GST_Dict::idx out of range!");
        }

        if (!_m.count(_keys[idx])) {
            // This should not happen though.
            assert(0 && "GST_Dict::key out of range!");
        }
        T dst = _m.at(_keys[idx]);
        return dst;
    }

    bool count(const std::string& key) const {
        assert(_m.size() == _keys.size() && "GST_Dict::size mismatch!");
        return _m.count(key);
    }

    void insert(const std::string& key, const T& value) {
        if (_m.count(key)) {
            assert(0 && "GST_Dict::duplicate key");
            // overwrite existing value
        } else {
            _keys.push_back(key);
        }

        _m[key] = value;
        assert(_m.size() == _keys.size() && "GST_Dict::insert size mismatch!");
    }

    void insert(const std::string& key, T&& value) {
        if (_m.count(key)) {
            // overwrite existing value
        } else {
            _keys.push_back(key);
        }

        _m[key] = std::move(value);
    }

    bool at(const std::string& key, T& dst) const {
        if (!_m.count(key)) {
            // This should not happen though.
            return false;
        }

        dst = _m.at(key);

        return true;
    }
    T at(const std::string& key) const {
        if (!_m.count(key)) {  // This should not happen though.
            assert(0 && "GST_Dict::key out of range!");
        }

        T dst = _m.at(key);
        return dst;
    }

    const std::vector<std::string>& keys() const { return _keys; }

    size_t size() const { return _m.size(); }

    bool erase(const std::string& key) {
        // simple linear search
        for (size_t i = 0; i < _keys.size(); i++) {
            if (_keys[i] == key) {
                _keys.erase(_keys.begin() + i);
                _m.erase(key);
                return true;
            }
        }
        assert(0 && "GST_Dict erase none=");
        return false;
    }

    virtual void Clear() {
        _keys.clear();
        _m.clear();
    }

   private:
    std::vector<std::string> _keys;
    //  std::mapby default maintains elements in sorted order based on the key, not the insertion order.
    std::map<std::string, T> _m;
};

// c++20 has some problems when use std::priority_queue
template <class T>
class SortedVectorPQ {
   public:
    // Always sorted in descending order: largest first, smallest last.
    void push(const T& x) {
        auto it = std::lower_bound(data_.begin(), data_.end(), x, [](const T& a, const T& b) { return a > b; }  // descending
        );
        data_.insert(it, x);
    }

    T pop() {
        T x = data_.back();
        data_.pop_back();
        return x;
    }

    const T& top() const {
        return data_.back();  // smallest element (end)
    }

    bool empty() const { return data_.empty(); }

    size_t size() const { return data_.size(); }

    void reserve(size_t n) { data_.reserve(n); }

   private:
    std::vector<T> data_;
};

class SafeExit : public std::exception {
   private:
    std::string message;
    int exit_code;
    std::chrono::system_clock::time_point timestamp;
    std::string location;

   public:
    enum class ExitReason { NORMAL, DEBUG, ERROR, USER_REQUEST, SYSTEM_FAILURE, VALIDATION_ERROR };

    SafeExit(const std::string& msg, int code = 1, ExitReason reason = ExitReason::ERROR, const std::string& loc = "")
        : message(msg), exit_code(code), timestamp(std::chrono::system_clock::now()), location(loc), reason(reason) {
        message = msg;
    }

    const char* what() const noexcept override { return message.c_str(); }

    int getExitCode() const { return exit_code; }
    ExitReason getReason() const { return reason; }
    auto getTimestamp() const { return timestamp; }
    std::string getLocation() const { return location; }

    std::string getFormattedInfo() const {
        std::ostringstream oss;
        auto time_t = std::chrono::system_clock::to_time_t(timestamp);
        oss << "SafeExit: " << message << "\n\tCode=" << exit_code << "\tReason=" << static_cast<int>(reason) << "\n\t" << std::ctime(&time_t) << "\tLocation@"
            << location << std::endl;
        return oss.str();
    }

   private:
    ExitReason reason;
};

class SourceLocation {
   public:
#if defined(__has_builtin)
#if __has_builtin(__builtin_COLUMN)
#define _HAS_COLUMN_ 1
#endif
#endif
    static constexpr SourceLocation current(const char* file = __builtin_FILE(), const char* func = __builtin_FUNCTION(),
                                            std::uint_least32_t line = __builtin_LINE(),
                                            std::uint_least32_t column =
#if defined(_HAS_COLUMN_)
                                                __builtin_COLUMN()
#else
                                                0
#endif
                                                ) noexcept {
        return SourceLocation(file, func, line, column);
    }

    constexpr const char* file_name() const noexcept { return file_; }
    constexpr const char* function_name() const noexcept { return func_; }
    constexpr std::uint_least32_t line() const noexcept { return line_; }
    constexpr std::uint_least32_t column() const noexcept { return column_; }
    std::string DumpX(int type, const std::string& title = "", int flag = 0x0);
   private:
    constexpr SourceLocation(const char* f, const char* fn, std::uint_least32_t l, std::uint_least32_t c) noexcept
        : file_(f), func_(fn), line_(l), column_(c) {}

    const char* file_;
    const char* func_;
    std::uint_least32_t line_;
    std::uint_least32_t column_;
};
#define SRC_LOC SourceLocation::current()

#define K_EXIT(code) throw SafeExit("", code, SafeExit::ExitReason::SYSTEM_FAILURE, __func__);
inline void K_EXIT_NOW(int code) {
    fprintf(stderr,
            "\n"
            "\033[1;31m"
            "╔══════════════════════════════════════╗\n"
            "║  🛑  EXIT_NOW   code=%8d   ║\n"
            "╚══════════════════════════════════════╝\n"
            "\033[0m\n",
            code);
    exit(code);
}

const std::vector<std::string> SOME_prompts = {"hello",
                                               "What is the capital of Shanghai?",
                                               "Who wrote the play Romeo and Juliet?",
                                               "In which year did the Titanic sink?",
                                               "What is the chemical symbol for the element gold?",
                                               "What is the longest river in the world?",
                                               "Sally (a girl) has 3 brothers. Each brother has 2 sisters. How many sisters does Sally have?",
                                               "How many games did Arsenal FC go unbeaten during the 2003-2004 season of the English Premier League",
                                               "I get out on the top floor (third floor) at street level. How many stories is the building above the ground?",
                                               "天命玄鸟,降而生生. 玄鸟是什么鸟?"};
const std::vector<std::string> SOME_answers = {
    "Hello! How can I assist you today?",
    "The capital of Shanghai is Shanghai.",
    "The play *Romeo and Juliet* was written by William Shakespeare. It was first performed in 1595 at the Globe Theatre in London. The story is a tragic love "
    "story set in a feud between families, and it remains one of Shakespeare's most famous and widely performed plays.",
    "The Titanic sank on 19 October 1912.",
    "The chemical symbol for the element gold is Au.",
    "The longest river in the world is the Nile River. It flows through several countries in North Africa and is one of the most significant rivers in the "
    "world. The Nile is approximately 6,650 miles long.",
    "Sally has 1 sister.",
    "Arsenal FC went unbeaten in 23 games during the 2003–04 English Premier League season. This was a remarkable achievement, and it's still remembered as "
    "one of the greatest successes in the club's history.",
    "So, the number of stories above the ground is: 3.",
    "“天命玄鸟，降而生生”出自《诗经·天问》，其中“玄鸟”是一种传说中的鸟。根据古代文献记载，玄鸟被认为是具有超自然力量的神鸟，象征着生命的延续和宇宙的运转。在《"
    "易经》和《周易》中，“玄鸟”常被用来象征“天”与“道”，代表着万物的起源与自然的和谐。因此，玄鸟在传统文化中具有重要的象征意义。"};
