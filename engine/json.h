// Container utility adapted from the local qwen4-engine and nemochonk-engine projects.
// Minimal, zero-dependency C++20 JSON DOM, RFC 8259 parser, and serializer for Glimmer.
// Preserves object key insertion order and bounds nesting depth (default 256) to prevent stack overflow.
#pragma once

#ifdef __SSE2__
#include <emmintrin.h>
#endif
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <istream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace glimmer {

struct JsonError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

class Json {
 public:
  enum class Kind { Null, Discarded, Bool, Int, Uint, Float, String, Array, Object };
  enum class Utf8Mode { Strict, Replace };

  using Array = std::vector<Json>;
  using Object = std::vector<std::pair<std::string, Json>>;
  using exception = JsonError;

 private:
  Kind kind_ = Kind::Null;
  std::variant<std::monostate, bool, int64_t, uint64_t, double, std::string, Array, Object> val_;

  static Json make_discarded() {
    Json j;
    j.kind_ = Kind::Discarded;
    return j;
  }

  template <bool IsConst>
  class IterBase {
    using ArrPtr = std::conditional_t<IsConst, const Json*, Json*>;
    using ObjPtr =
        std::conditional_t<IsConst, const std::pair<std::string, Json>*, std::pair<std::string, Json>*>;
    using Ref = std::conditional_t<IsConst, const Json&, Json&>;
    using Ptr = std::conditional_t<IsConst, const Json*, Json*>;
    bool is_obj_ = false;
    ArrPtr arr_ = nullptr;
    ObjPtr obj_ = nullptr;

   public:
    IterBase() = default;
    explicit IterBase(ArrPtr p) : is_obj_(false), arr_(p) {}
    explicit IterBase(ObjPtr p) : is_obj_(true), obj_(p) {}

    Ref operator*() const {
      return is_obj_ ? obj_->second : *arr_;
    }
    Ptr operator->() const {
      return is_obj_ ? &obj_->second : arr_;
    }
    const std::string& key() const {
      if (!is_obj_)
        throw JsonError("json iterator is not over an object");
      return obj_->first;
    }
    Ref value() const {
      return operator*();
    }
    IterBase& operator++() {
      if (is_obj_)
        ++obj_;
      else
        ++arr_;
      return *this;
    }
    IterBase operator++(int) {
      IterBase t = *this;
      ++(*this);
      return t;
    }
    bool operator==(const IterBase& o) const {
      return is_obj_ == o.is_obj_ && (is_obj_ ? obj_ == o.obj_ : arr_ == o.arr_);
    }
    bool operator!=(const IterBase& o) const {
      return !(*this == o);
    }
  };

 public:
  using iterator = IterBase<false>;
  using const_iterator = IterBase<true>;

  // ---- constructors
  Json() : kind_(Kind::Null), val_(std::monostate{}) {}
  Json(std::nullptr_t) : kind_(Kind::Null), val_(std::monostate{}) {}
  explicit Json(Kind k) : kind_(k) {
    if (k == Kind::Bool)
      val_ = false;
    else if (k == Kind::Int)
      val_ = int64_t{0};
    else if (k == Kind::Uint)
      val_ = uint64_t{0};
    else if (k == Kind::Float)
      val_ = 0.0;
    else if (k == Kind::String)
      val_ = std::string{};
    else if (k == Kind::Array)
      val_ = Array{};
    else if (k == Kind::Object)
      val_ = Object{};
    else
      val_ = std::monostate{};
  }
  Json(bool b) : kind_(Kind::Bool), val_(b) {}
  template <class I>
    requires(std::is_integral_v<I> && !std::is_same_v<I, bool>)
  Json(I n) {
    if constexpr (std::is_unsigned_v<I>) {
      kind_ = Kind::Uint;
      val_ = static_cast<uint64_t>(n);
    } else {
      kind_ = Kind::Int;
      val_ = static_cast<int64_t>(n);
    }
  }
  template <class F>
    requires(std::is_floating_point_v<F>)
  Json(F d) : kind_(Kind::Float), val_(static_cast<double>(d)) {}
  Json(const char* s) : kind_(Kind::String), val_(std::string(s ? s : "")) {}
  Json(std::string s) : kind_(Kind::String), val_(std::move(s)) {}
  Json(std::string_view s) : kind_(Kind::String), val_(std::string(s)) {}
  Json(Array a) : kind_(Kind::Array), val_(std::move(a)) {}
  Json(Object o) : kind_(Kind::Object), val_(std::move(o)) {}

  template <class T>
    requires(!std::is_same_v<T, Json>)
  Json(const std::vector<T>& v) : kind_(Kind::Array), val_(Array{}) {
    auto& a = std::get<Array>(val_);
    a.reserve(v.size());
    for (const T& x : v)
      a.emplace_back(x);
  }

  // Initializer list: builds an Object when every item is a 2-element [string, value] pair, otherwise an
  // Array.
  Json(std::initializer_list<Json> init) {
    bool is_obj = init.size() > 0;
    for (const Json& el : init) {
      if (!el.is_array() || el.size() != 2 || !el.as_array()[0].is_string()) {
        is_obj = false;
        break;
      }
    }
    if (is_obj) {
      kind_ = Kind::Object;
      Object o;
      o.reserve(init.size());
      for (const Json& el : init) {
        const auto& pair = el.as_array();
        set_entry(o, pair[0].as_string(), pair[1]);
      }
      val_ = std::move(o);
    } else {
      kind_ = Kind::Array;
      val_ = Array(init.begin(), init.end());
    }
  }

  static Json object() {
    return Json(Kind::Object);
  }
  static Json array() {
    return Json(Kind::Array);
  }
  static Json array(std::initializer_list<Json> init) {
    return Json(Array(init.begin(), init.end()));
  }
  static Json discarded() {
    return make_discarded();
  }

  // ---- type predicates
  Kind type() const noexcept {
    return kind_;
  }
  bool is_null() const noexcept {
    return kind_ == Kind::Null;
  }
  bool is_discarded() const noexcept {
    return kind_ == Kind::Discarded;
  }
  bool is_boolean() const noexcept {
    return kind_ == Kind::Bool;
  }
  bool is_number_integer() const noexcept {
    return kind_ == Kind::Int || kind_ == Kind::Uint;
  }
  bool is_number_unsigned() const noexcept {
    return kind_ == Kind::Uint || (kind_ == Kind::Int && std::get<int64_t>(val_) >= 0);
  }
  bool is_number_float() const noexcept {
    return kind_ == Kind::Float;
  }
  bool is_number() const noexcept {
    return kind_ == Kind::Int || kind_ == Kind::Uint || kind_ == Kind::Float;
  }
  bool is_string() const noexcept {
    return kind_ == Kind::String;
  }
  bool is_array() const noexcept {
    return kind_ == Kind::Array;
  }
  bool is_object() const noexcept {
    return kind_ == Kind::Object;
  }

  size_t size() const noexcept {
    if (kind_ == Kind::Array)
      return std::get<Array>(val_).size();
    if (kind_ == Kind::Object)
      return std::get<Object>(val_).size();
    if (kind_ == Kind::String)
      return std::get<std::string>(val_).size();
    return kind_ == Kind::Null || kind_ == Kind::Discarded ? 0 : 1;
  }
  bool empty() const noexcept {
    return size() == 0;
  }

  // ---- direct container views
  const std::string& as_string() const {
    if (kind_ != Kind::String)
      throw JsonError("expected JSON string");
    return std::get<std::string>(val_);
  }
  const Array& as_array() const {
    if (kind_ != Kind::Array)
      throw JsonError("expected JSON array");
    return std::get<Array>(val_);
  }
  Array& as_array() {
    if (kind_ != Kind::Array)
      throw JsonError("expected JSON array");
    return std::get<Array>(val_);
  }
  const Object& items() const {
    if (kind_ != Kind::Object)
      throw JsonError("expected JSON object");
    return std::get<Object>(val_);
  }
  Object& items() {
    if (kind_ != Kind::Object)
      throw JsonError("expected JSON object");
    return std::get<Object>(val_);
  }

  template <class Ref>
  const std::string& get_ref() const {
    static_assert(std::is_same_v<Ref, const std::string&>);
    return as_string();
  }

  // ---- typed extraction
  template <class T>
  T get() const {
    if constexpr (std::is_same_v<T, Json>) {
      return *this;
    } else if constexpr (std::is_same_v<T, bool>) {
      if (kind_ != Kind::Bool)
        throw JsonError("expected JSON boolean");
      return std::get<bool>(val_);
    } else if constexpr (std::is_same_v<T, std::string>) {
      return as_string();
    } else if constexpr (std::is_integral_v<T>) {
      if (kind_ == Kind::Int) {
        const int64_t v = std::get<int64_t>(val_);
        if constexpr (std::is_unsigned_v<T>) {
          if (v < 0 || uint64_t(v) > std::numeric_limits<T>::max())
            throw JsonError("integer overflow");
        } else {
          if (v < std::numeric_limits<T>::min() || v > std::numeric_limits<T>::max())
            throw JsonError("integer overflow");
        }
        return static_cast<T>(v);
      }
      if (kind_ == Kind::Uint) {
        const uint64_t v = std::get<uint64_t>(val_);
        {
          if (v > static_cast<uint64_t>(std::numeric_limits<T>::max()))
            throw JsonError("integer overflow");
        }
        return static_cast<T>(v);
      }
      throw JsonError("expected JSON integer");
    } else if constexpr (std::is_floating_point_v<T>) {
      if (kind_ == Kind::Float)
        return static_cast<T>(std::get<double>(val_));
      if (kind_ == Kind::Int)
        return static_cast<T>(std::get<int64_t>(val_));
      if (kind_ == Kind::Uint)
        return static_cast<T>(std::get<uint64_t>(val_));
      throw JsonError("expected JSON number");
    } else if constexpr (is_std_vector<T>::value) {
      using Elem = typename T::value_type;
      const Array& a = as_array();
      T out;
      out.reserve(a.size());
      for (const Json& el : a)
        out.push_back(el.get<Elem>());
      return out;
    } else {
      static_assert(always_false<T>::value, "unsupported Json::get<T>() target type");
    }
  }

  // ---- object / array lookup and mutation
  bool contains(std::string_view key) const noexcept {
    if (kind_ != Kind::Object)
      return false;
    for (const auto& [k, _] : std::get<Object>(val_))
      if (k == key)
        return true;
    return false;
  }

  const_iterator find(std::string_view key) const noexcept {
    if (kind_ != Kind::Object)
      return end();
    const auto& o = std::get<Object>(val_);
    for (size_t i = 0; i < o.size(); ++i)
      if (o[i].first == key)
        return const_iterator(o.data() + i);
    return end();
  }
  iterator find(std::string_view key) noexcept {
    if (kind_ != Kind::Object)
      return end();
    auto& o = std::get<Object>(val_);
    for (size_t i = 0; i < o.size(); ++i)
      if (o[i].first == key)
        return iterator(o.data() + i);
    return end();
  }

  const Json& at(std::string_view key) const {
    const auto it = find(key);
    if (it == end())
      throw JsonError("missing JSON key '" + std::string(key) + "'");
    return *it;
  }
  const Json& operator[](std::string_view key) const {
    return at(key);
  }
  Json& operator[](std::string_view key) {
    if (kind_ == Kind::Null) {
      kind_ = Kind::Object;
      val_ = Object{};
    }
    if (kind_ != Kind::Object)
      throw JsonError("cannot index non-object by key");
    auto& o = std::get<Object>(val_);
    for (auto& [k, v] : o)
      if (k == key)
        return v;
    o.emplace_back(std::string(key), Json{});
    return o.back().second;
  }

  const Json& operator[](size_t idx) const {
    const auto& a = as_array();
    if (idx >= a.size())
      throw JsonError("JSON array index out of bounds");
    return a[idx];
  }
  Json& operator[](size_t idx) {
    auto& a = as_array();
    if (idx >= a.size())
      throw JsonError("JSON array index out of bounds");
    return a[idx];
  }

  void push_back(Json v) {
    if (kind_ == Kind::Null) {
      kind_ = Kind::Array;
      val_ = Array{};
    }
    if (kind_ != Kind::Array)
      throw JsonError("push_back requires JSON array");
    std::get<Array>(val_).push_back(std::move(v));
  }

  std::string value(std::string_view key, const char* fallback) const {
    const auto it = find(key);
    return it == end() ? std::string(fallback ? fallback : "") : it->get<std::string>();
  }
  template <class T>
  T value(std::string_view key, const T& fallback) const {
    const auto it = find(key);
    return it == end() ? fallback : it->get<T>();
  }

  const_iterator begin() const noexcept {
    if (kind_ == Kind::Array)
      return const_iterator(std::get<Array>(val_).data());
    if (kind_ == Kind::Object)
      return const_iterator(std::get<Object>(val_).data());
    return const_iterator(static_cast<const Json*>(nullptr));
  }
  const_iterator end() const noexcept {
    if (kind_ == Kind::Array) {
      const auto& a = std::get<Array>(val_);
      return const_iterator(a.data() + a.size());
    }
    if (kind_ == Kind::Object) {
      const auto& o = std::get<Object>(val_);
      return const_iterator(o.data() + o.size());
    }
    return const_iterator(static_cast<const Json*>(nullptr));
  }
  iterator begin() noexcept {
    if (kind_ == Kind::Array)
      return iterator(std::get<Array>(val_).data());
    if (kind_ == Kind::Object)
      return iterator(std::get<Object>(val_).data());
    return iterator(static_cast<Json*>(nullptr));
  }
  iterator end() noexcept {
    if (kind_ == Kind::Array) {
      auto& a = std::get<Array>(val_);
      return iterator(a.data() + a.size());
    }
    if (kind_ == Kind::Object) {
      auto& o = std::get<Object>(val_);
      return iterator(o.data() + o.size());
    }
    return iterator(static_cast<Json*>(nullptr));
  }

  // ---- comparisons
  bool operator==(const Json& o) const {
    if (is_number() && o.is_number()) {
      if (kind_ == Kind::Int && o.kind_ == Kind::Int)
        return std::get<int64_t>(val_) == std::get<int64_t>(o.val_);
      if (kind_ == Kind::Uint && o.kind_ == Kind::Uint)
        return std::get<uint64_t>(val_) == std::get<uint64_t>(o.val_);
      if (kind_ == Kind::Int && o.kind_ == Kind::Uint) {
        const int64_t a = std::get<int64_t>(val_);
        return a >= 0 && static_cast<uint64_t>(a) == std::get<uint64_t>(o.val_);
      }
      if (kind_ == Kind::Uint && o.kind_ == Kind::Int) {
        const int64_t b = std::get<int64_t>(o.val_);
        return b >= 0 && std::get<uint64_t>(val_) == static_cast<uint64_t>(b);
      }
      return get<double>() == o.get<double>();
    }
    if (kind_ != o.kind_)
      return false;
    switch (kind_) {
      case Kind::Null:
      case Kind::Discarded:
        return true;
      case Kind::Bool:
        return std::get<bool>(val_) == std::get<bool>(o.val_);
      case Kind::String:
        return std::get<std::string>(val_) == std::get<std::string>(o.val_);
      case Kind::Array:
        return std::get<Array>(val_) == std::get<Array>(o.val_);
      case Kind::Object: {
        const auto& a = std::get<Object>(val_);
        const auto& b = std::get<Object>(o.val_);
        if (a.size() != b.size())
          return false;
        for (const auto& [k, v] : a) {
          const auto it = o.find(k);
          if (it == o.end() || !(*it == v))
            return false;
        }
        return true;
      }
      default:
        return false;
    }
  }
  bool operator!=(const Json& o) const {
    return !(*this == o);
  }
  bool operator==(std::string_view s) const noexcept {
    return kind_ == Kind::String && std::get<std::string>(val_) == s;
  }
  bool operator!=(std::string_view s) const noexcept {
    return !(*this == s);
  }
  bool operator==(const std::string& s) const noexcept {
    return *this == std::string_view(s);
  }
  bool operator!=(const std::string& s) const noexcept {
    return !(*this == s);
  }
  bool operator==(const char* s) const noexcept {
    return s && *this == std::string_view(s);
  }
  bool operator!=(const char* s) const noexcept {
    return !(*this == s);
  }

  // ---- serializer
  std::string dump(Utf8Mode utf8 = Utf8Mode::Replace) const {
    std::string out;
    write_value(out, utf8);
    return out;
  }

  // ---- parser (RFC 8259)
  static Json parse(std::string_view input, bool allow_exceptions = true, int max_depth = 256) {
    Parser p{input, 0, max_depth};
    try {
      p.skip_ws();
      Json v = p.parse_value(0);
      p.skip_ws();
      if (p.pos != p.s.size())
        throw JsonError("unexpected trailing data in JSON");
      return v;
    } catch (const JsonError&) {
      if (allow_exceptions)
        throw;
      return make_discarded();
    }
  }

  static Json parse(std::istream& in, bool allow_exceptions = true, int max_depth = 256) {
    std::ostringstream ss;
    ss << in.rdbuf();
    return parse(ss.str(), allow_exceptions, max_depth);
  }

 private:
  template <class T>
  struct is_std_vector : std::false_type {};
  template <class T>
  struct is_std_vector<std::vector<T>> : std::true_type {};
  template <class T>
  struct always_false : std::false_type {};

  static void set_entry(Object& o, const std::string& key, Json val) {
    for (auto& [k, v] : o) {
      if (k == key) {
        v = std::move(val);
        return;
      }
    }
    o.emplace_back(key, std::move(val));
  }

  static void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
      out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
      out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
      out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
      out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
  }

  static void write_string(std::string& out, std::string_view s, Utf8Mode mode) {
    out.push_back('"');
    const size_t n = s.size();
    for (size_t i = 0; i < n;) {
      const unsigned char c = static_cast<unsigned char>(s[i]);
      if (c < 0x80u) {
        switch (c) {
          case '"':
            out += "\\\"";
            break;
          case '\\':
            out += "\\\\";
            break;
          case '\b':
            out += "\\b";
            break;
          case '\f':
            out += "\\f";
            break;
          case '\n':
            out += "\\n";
            break;
          case '\r':
            out += "\\r";
            break;
          case '\t':
            out += "\\t";
            break;
          default:
            if (c < 0x20u) {
              char b[8];
              std::snprintf(b, sizeof b, "\\u%04x", c);
              out += b;
            } else {
              out.push_back(static_cast<char>(c));
            }
        }
        ++i;
        continue;
      }
      // Validate multibyte UTF-8 sequence.
      size_t len = 0;
      uint32_t cp = 0;
      bool valid = false;
      if ((c & 0xE0u) == 0xC0u && i + 1 < n) {
        const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
        if ((c1 & 0xC0u) == 0x80u) {
          cp = ((c & 0x1Fu) << 6) | (c1 & 0x3Fu);
          valid = cp >= 0x80u;
          len = 2;
        }
      } else if ((c & 0xF0u) == 0xE0u && i + 2 < n) {
        const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
        const unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
        if ((c1 & 0xC0u) == 0x80u && (c2 & 0xC0u) == 0x80u) {
          cp = ((c & 0x0Fu) << 12) | ((c1 & 0x3Fu) << 6) | (c2 & 0x3Fu);
          valid = cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu);
          len = 3;
        }
      } else if ((c & 0xF8u) == 0xF0u && i + 3 < n) {
        const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
        const unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
        const unsigned char c3 = static_cast<unsigned char>(s[i + 3]);
        if ((c1 & 0xC0u) == 0x80u && (c2 & 0xC0u) == 0x80u && (c3 & 0xC0u) == 0x80u) {
          cp = ((c & 0x07u) << 18) | ((c1 & 0x3Fu) << 12) | ((c2 & 0x3Fu) << 6) | (c3 & 0x3Fu);
          valid = cp >= 0x10000u && cp <= 0x10FFFFu;
          len = 4;
        }
      }
      if (valid) {
        out.append(s.data() + i, len);
        i += len;
      } else {
        if (mode == Utf8Mode::Strict)
          throw JsonError("invalid UTF-8 byte in JSON string");
        out.append("\xEF\xBF\xBD", 3);
        ++i;
      }
    }
    out.push_back('"');
  }

  void write_value(std::string& out, Utf8Mode utf8) const {
    switch (kind_) {
      case Kind::Null:
        out += "null";
        return;
      case Kind::Discarded:
        throw JsonError("cannot serialize discarded JSON value");
      case Kind::Bool:
        out += std::get<bool>(val_) ? "true" : "false";
        return;
      case Kind::Int: {
        char buf[32];
        const auto [p, ec] = std::to_chars(buf, buf + sizeof buf, std::get<int64_t>(val_));
        out.append(buf, p);
        return;
      }
      case Kind::Uint: {
        char buf[32];
        const auto [p, ec] = std::to_chars(buf, buf + sizeof buf, std::get<uint64_t>(val_));
        out.append(buf, p);
        return;
      }
      case Kind::Float: {
        const double d = std::get<double>(val_);
        if (!std::isfinite(d)) {
          out += "null";
          return;
        }
        char buf[64];
        const auto [p, ec] = std::to_chars(buf, buf + sizeof buf, d);
        std::string_view sv(buf, p);
        out.append(sv);
        if (sv.find('.') == std::string_view::npos && sv.find('e') == std::string_view::npos &&
            sv.find('E') == std::string_view::npos) {
          out += ".0";
        }
        return;
      }
      case Kind::String:
        write_string(out, std::get<std::string>(val_), utf8);
        return;
      case Kind::Array: {
        out.push_back('[');
        const auto& a = std::get<Array>(val_);
        for (size_t i = 0; i < a.size(); ++i) {
          if (i)
            out.push_back(',');
          a[i].write_value(out, utf8);
        }
        out.push_back(']');
        return;
      }
      case Kind::Object: {
        out.push_back('{');
        const auto& o = std::get<Object>(val_);
        for (size_t i = 0; i < o.size(); ++i) {
          if (i)
            out.push_back(',');
          write_string(out, o[i].first, utf8);
          out.push_back(':');
          o[i].second.write_value(out, utf8);
        }
        out.push_back('}');
        return;
      }
    }
  }

  struct Parser {
    std::string_view s;
    size_t pos;
    int max_depth;

    void skip_ws() {
      while (pos < s.size()) {
        const char c = s[pos];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r')
          ++pos;
        else
          break;
      }
    }

    char peek() const {
      if (pos >= s.size())
        throw JsonError("unexpected end of JSON input");
      return s[pos];
    }

    uint32_t parse_hex4() {
      if (pos + 4 > s.size())
        throw JsonError("truncated \\uXXXX escape");
      uint32_t v = 0;
      for (int i = 0; i < 4; ++i) {
        const char c = s[pos++];
        uint32_t d;
        if (c >= '0' && c <= '9')
          d = c - '0';
        else if (c >= 'a' && c <= 'f')
          d = 10 + (c - 'a');
        else if (c >= 'A' && c <= 'F')
          d = 10 + (c - 'A');
        else
          throw JsonError("invalid hex digit in \\uXXXX escape");
        v = (v << 4) | d;
      }
      return v;
    }

    std::string parse_string() {
      if (peek() != '"')
        throw JsonError("expected '\"'");
      ++pos;
      std::string out;
      while (pos < s.size()) {
#ifdef __SSE2__
        // Copy runs of ordinary bytes in one operation, including UTF-8.
        // Stop at the first quote, escape or control for scalar handling.
        if (s.size() - pos >= 16) {
          size_t first = pos;
          do {
            auto v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s.data() + pos));
            auto special = _mm_or_si128(_mm_cmpeq_epi8(v, _mm_set1_epi8('"')),
                                        _mm_cmpeq_epi8(v, _mm_set1_epi8('\\')));
            auto control = _mm_cmpeq_epi8(_mm_min_epu8(v, _mm_set1_epi8(31)), v);
            unsigned mask = _mm_movemask_epi8(_mm_or_si128(special, control));
            if (mask) {
              pos += std::countr_zero(mask);
              break;
            }
            pos += 16;
          } while (s.size() - pos >= 16);
          out.append(s.data() + first, pos - first);
          if (pos == s.size()) break;
        }
#endif
        const unsigned char c = static_cast<unsigned char>(s[pos++]);
        if (c == '"')
          return out;
        if (c < 0x20u)
          throw JsonError("unescaped control character in JSON string");
        if (c != '\\') {
          out.push_back(static_cast<char>(c));
          continue;
        }
        if (pos >= s.size())
          throw JsonError("truncated escape sequence in JSON string");
        const char e = s[pos++];
        switch (e) {
          case '"':
            out.push_back('"');
            break;
          case '\\':
            out.push_back('\\');
            break;
          case '/':
            out.push_back('/');
            break;
          case 'b':
            out.push_back('\b');
            break;
          case 'f':
            out.push_back('\f');
            break;
          case 'n':
            out.push_back('\n');
            break;
          case 'r':
            out.push_back('\r');
            break;
          case 't':
            out.push_back('\t');
            break;
          case 'u': {
            uint32_t cp = parse_hex4();
            if (cp >= 0xD800u && cp <= 0xDBFFu) {
              if (pos + 2 > s.size() || s[pos] != '\\' || s[pos + 1] != 'u')
                throw JsonError("unpaired high UTF-16 surrogate in JSON string");
              pos += 2;
              const uint32_t lo = parse_hex4();
              if (lo < 0xDC00u || lo > 0xDFFFu)
                throw JsonError("invalid low UTF-16 surrogate in JSON string");
              cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
            } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
              throw JsonError("unpaired low UTF-16 surrogate in JSON string");
            }
            append_utf8(out, cp);
            break;
          }
          default:
            throw JsonError("invalid escape character in JSON string");
        }
      }
      throw JsonError("unterminated JSON string");
    }

    Json parse_number() {
      const size_t start = pos;
      bool neg = false;
      if (s[pos] == '-') {
        neg = true;
        ++pos;
        if (pos >= s.size())
          throw JsonError("invalid JSON number");
      }
      if (s[pos] == '0') {
        ++pos;
        if (pos < s.size() && s[pos] >= '0' && s[pos] <= '9')
          throw JsonError("leading zero in JSON number");
      } else if (s[pos] >= '1' && s[pos] <= '9') {
        while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9')
          ++pos;
      } else {
        throw JsonError("invalid JSON number");
      }
      bool is_float = false;
      if (pos < s.size() && s[pos] == '.') {
        is_float = true;
        ++pos;
        if (pos >= s.size() || s[pos] < '0' || s[pos] > '9')
          throw JsonError("missing fractional digits in JSON number");
        while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9')
          ++pos;
      }
      if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
        is_float = true;
        ++pos;
        if (pos < s.size() && (s[pos] == '+' || s[pos] == '-'))
          ++pos;
        if (pos >= s.size() || s[pos] < '0' || s[pos] > '9')
          throw JsonError("missing exponent digits in JSON number");
        while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9')
          ++pos;
      }
      const std::string_view tok = s.substr(start, pos - start);
      if (!is_float) {
        if (neg) {
          int64_t iv = 0;
          const auto [p, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), iv);
          if (ec == std::errc{} && p == tok.data() + tok.size())
            return Json(iv);
        } else {
          uint64_t uv = 0;
          const auto [p, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), uv);
          if (ec == std::errc{} && p == tok.data() + tok.size()) {
            if (uv <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
              return Json(static_cast<int64_t>(uv));
            return Json(uv);
          }
        }
      }
      double dv = 0.0;
      const auto [p, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), dv);
      if (ec != std::errc{} || p != tok.data() + tok.size() || !std::isfinite(dv))
        throw JsonError("JSON number out of range");
      return Json(dv);
    }

    Json parse_value(int depth) {
      if (depth > max_depth)
        throw JsonError("JSON nesting depth exceeds limit");
      const char c = peek();
      if (c == 'n') {
        if (s.substr(pos, 4) != "null")
          throw JsonError("invalid literal");
        pos += 4;
        return Json(nullptr);
      }
      if (c == 't') {
        if (s.substr(pos, 4) != "true")
          throw JsonError("invalid literal");
        pos += 4;
        return Json(true);
      }
      if (c == 'f') {
        if (s.substr(pos, 5) != "false")
          throw JsonError("invalid literal");
        pos += 5;
        return Json(false);
      }
      if (c == '"')
        return Json(parse_string());
      if (c == '-' || (c >= '0' && c <= '9'))
        return parse_number();
      if (c == '[') {
        if (depth + 1 > max_depth)
          throw JsonError("JSON nesting depth exceeds limit");
        ++pos;
        Array arr;
        skip_ws();
        if (peek() == ']') {
          ++pos;
          return Json(std::move(arr));
        }
        for (;;) {
          arr.push_back(parse_value(depth + 1));
          skip_ws();
          const char sep = peek();
          if (sep == ']') {
            ++pos;
            return Json(std::move(arr));
          }
          if (sep != ',')
            throw JsonError("expected ',' or ']' in JSON array");
          ++pos;
          skip_ws();
        }
      }
      if (c == '{') {
        if (depth + 1 > max_depth)
          throw JsonError("JSON nesting depth exceeds limit");
        ++pos;
        Object obj;
        std::unordered_map<std::string, size_t> seen;
        skip_ws();
        if (peek() == '}') {
          ++pos;
          return Json(std::move(obj));
        }
        for (;;) {
          if (peek() != '"')
            throw JsonError("expected string key in JSON object");
          std::string k = parse_string();
          skip_ws();
          if (peek() != ':')
            throw JsonError("expected ':' after JSON object key");
          ++pos;
          skip_ws();
          Json v = parse_value(depth + 1);
          if (seen.empty() && obj.size() >= 16) {
            seen.reserve(obj.size() * 2);
            for (size_t i = 0; i < obj.size(); ++i)
              seen[obj[i].first] = i;
          }
          if (!seen.empty()) {
            auto [it, inserted] = seen.emplace(k, obj.size());
            if (inserted)
              obj.emplace_back(std::move(k), std::move(v));
            else
              throw JsonError("duplicate JSON object key");
          } else {
            for (const auto& el : obj)
              if (el.first == k)
                throw JsonError("duplicate JSON object key");
            obj.emplace_back(std::move(k), std::move(v));
          }
          skip_ws();
          const char sep = peek();
          if (sep == '}') {
            ++pos;
            return Json(std::move(obj));
          }
          if (sep != ',')
            throw JsonError("expected ',' or '}' in JSON object");
          ++pos;
          skip_ws();
        }
      }
      throw JsonError(std::string("unexpected character '") + c + "' in JSON");
    }
  };
};

}  // namespace glimmer
