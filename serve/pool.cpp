#include "pool.h"

#include <algorithm>
#include <iostream>
#include <syncstream>

#include "gguf.h"
#include "http.h"

namespace glimmer {
namespace {
using namespace std::chrono_literals;
constexpr size_t MiB = 1ull << 20;
// Leave room for the feature ring and the per-slot assistant, including
// packed proposal scratch space. The model itself is shared.
constexpr size_t FeaturesMiB = 260, AssistantMiB = 136;
std::string field(const Json& request, std::string_view name) {
  if (!request.contains(name) || request.at(name).is_null()) return {};
  const auto& value = request.at(name).as_string();
  check(value.size() <= 256, "Session identifiers must be at most 256 bytes");
  return value;
}
size_t free_bytes() {
  size_t free, total;
  GPU(cudaMemGetInfo(&free, &total));
  return free;
}
}  // namespace

EnginePool::EnginePool(RuntimeConfig cfg, const Tokenizer& tokenizer, const ServerOptions& opts)
    : capacity(cfg.context), config(std::move(cfg)), tok(tokenizer), options(opts) {
  config.normalize();
  check(options.parallel >= 1 && options.parallel <= MaxParallel, "--parallel must be between 1 and 4");
  check(options.queue_limit >= 0 && options.queue_limit <= 64, "--queue must be between 0 and 64");
  check(options.ram_slots >= 0 && options.ram_slots <= 8, "--ram-slots must be between 0 and 8");
}

void EnginePool::enqueue(Ticket& t) {
  std::lock_guard guard(lock);
  // Reserve available slots for distinct runnable sessions while another
  // thread prepares its inputs. Requests blocked by a busy key or by a
  // barrier consume queue capacity, even with idle GPU slots.
  int running = active;
  bool barrier = preparing && preparing->exclusive;
  auto claim = [&](Ticket* next) {
    if (barrier || running == options.parallel) return;
    if (next->exclusive) {
      barrier = true;
      if (!running) ++running;
      return;
    }
    if (!next->blocked()) ++running;
  };
  for (auto* other : waiting) claim(other);
  claim(&t);
  if (active + int(waiting.size()) + 1 - running > options.queue_limit) {
    if (!t.admin) ++totals.rejected;
    throw HttpError(429, "Generation queue is full");
  }
  waiting.push_back(&t);
  if (!t.admin && totals.outstanding++ == 0) totals.since = Clock::now();
  batcher.set_clients(active + int(waiting.size()));
}

EnginePool::Ticket::Ticket(EnginePool& p, const Json& req, std::string_view session, bool chat)
    : pool(p) {
  auto user = field(req, "user");
  auto tag = session.empty() ? field(req, "prompt_cache_key") : std::string(session);
  check(tag.size() <= 256, "Session identifiers must be at most 256 bytes");
  auto scope = std::to_string(user.size()) + "/" + user;
  if (!user.empty() || !tag.empty()) key = scope + tag;
  auto parent = field(req, "prompt_cache_source");
  if (!parent.empty()) {
    check(!tag.empty() && tag != parent, "A shared prompt needs a distinct destination session");
    source = scope + parent;
  }
  // Routing only. The runtime verifies every token and attachment.
  // Don't log or expose this hash or use it as a session identifier.
  auto route_text = [&](const Json& text) {
    if (hint || !key.empty() || !text.is_string()) return;
    std::string_view content = text.as_string();
    hint = std::hash<std::string_view>{}(content.substr(0, 512));
    long_text = content.size() >= 8192;
  };
  if (chat) {
    for (const auto& m : req.at("messages")) {
      if (!m.contains("content")) continue;
      auto& content = m.at("content");
      if (m.value("role", "") == "user") route_text(content);
      if (content.is_array()) {
        for (const auto& part : content) {
          auto kind = part.value("type", "");
          if (kind == "text" || kind == "input_text" || kind == "output_text") {
            if (part.contains("text")) route_text(part.at("text"));
          } else {
            exclusive = true;
          }
        }
      }
    }
  } else if (req.contains("prompt")) {
    route_text(req.at("prompt"));
  }
  pool.enqueue(*this);
}

EnginePool::Ticket::Ticket(EnginePool& p) : pool(p), exclusive(true), admin(true) {
  pool.enqueue(*this);
}

bool EnginePool::in_use(const std::string& key) const {
  if (key.empty()) return false;
  return std::ranges::any_of(slots,
                             [&](const Slot& slot) { return slot.busy && slot.active_key == key; });
}

bool EnginePool::Ticket::blocked() const {
  // A branch may still be queued for its parent. A later turn in that
  // conversation must not take its destination slot first. The candidate
  // being checked by enqueue() is logically at the end of the queue.
  if (!key.empty()) {
    for (auto* prior : pool.waiting) {
      if (prior == this) break;
      if (prior->key == key) return true;
    }
  }
  return pool.in_use(key) || awaiting_source();
}

bool EnginePool::Ticket::awaiting_source() const {
  if (source.empty() || exclusive) return false;
  // A repeated hint on later turns should not make a resident branch
  // wait for its original document. Only inspect the separate LRU when
  // admission and model state are stable.
  if (!pool.preparing && pool.state == Loaded) {
    for (const auto& s : pool.slots)
      if (!s.busy && s.key == key && s.stats.position) return false;
    for (const auto& s : pool.parked)
      if (s.key == key) return false;
  }
  // Explicit branches of a document being read can reuse that pass.
  // Only depend on an admitted prefill, never on another waiting client.
  return std::ranges::any_of(
      pool.slots, [&](const Slot& s) { return s.phase == Slot::Prefill && s.active_key == source; });
}

bool EnginePool::Ticket::ready() const {
  if (pool.preparing || pool.retrying || pool.state == Releasing || pool.active >= pool.options.parallel)
    return false;
  // Use a resident session before another admission evicts it. Order
  // peers within each tier by arrival. The first runnable ticket can
  // lose at most one full batch of turns to these preferences.
  Ticket* first = nullptr;
  Ticket* parked = nullptr;
  for (auto* t : pool.waiting) {
    if (t->exclusive) {
      if (!first) return this == t && !pool.active;
      break;
    }
    if (t->blocked()) continue;
    if (!first) {
      first = t;
      if (t->bypassed >= pool.options.parallel) return this == t;
    }
    if (t->key.empty()) continue;
    for (const auto& slot : pool.slots)
      if (!slot.busy && slot.key == t->key && slot.stats.position >= 8192) return this == t;
    if (!parked && std::ranges::any_of(pool.parked, [&](const Parked& s) { return s.key == t->key; }))
      parked = t;
  }
  return this == (parked ? parked : first);
}

EnginePool::Slot& EnginePool::pick(const Ticket& t) {
  Slot* fallback = nullptr;
  Slot* anonymous = nullptr;
  Slot* oldest_anonymous = nullptr;
  Slot* empty = nullptr;
  Slot* parent = nullptr;
  for (int i = 0; i < options.parallel; ++i) {
    auto& s = slots[i];
    if (s.busy) continue;
    if (!t.source.empty() && s.key == t.source) {
      parent = &s;
      continue;
    }
    if (!empty && s.engine && s.key.empty() && !s.stats.position) empty = &s;
    if (s.engine && s.key == t.key) {
      if (!t.key.empty() || (t.hint && t.hint == s.hint)) return s;
      if (!anonymous || s.last_use > anonymous->last_use) anonymous = &s;
      if (!oldest_anonymous || s.last_use < oldest_anonymous->last_use) oldest_anonymous = &s;
    }
    if (!fallback || s.last_use < fallback->last_use) fallback = &s;
  }
  // Some clients have no way to send a session key. Avoid overwriting a
  // long document with a different one when another slot is available.
  // Respect explicit alternate RAM caching and fixed-size allocations.
  if (anonymous && anonymous->hint && anonymous->stats.position >= 8192 && t.long_text &&
      config.paged_kv && !config.ram_cache) {
    if (empty) return *empty;
    if (fallback && !fallback->engine) return *fallback;
    return *oldest_anonymous;
  }
  if (anonymous) return *anonymous;
  if (empty) return *empty;
  if (!fallback && parent) return *parent;
  check(fallback, "No free generation slot");
  return *fallback;
}

void EnginePool::Ticket::wait(const Cancel& cancel) {
  const auto start = Clock::now();
  std::unique_lock guard(pool.lock);
  while (!ready()) {
    guard.unlock();
    if (cancel()) throw Cancelled();
    guard.lock();
    pool.changed.wait_for(guard, 100ms, [&] { return ready(); });
  }
  pool.preparing = this;
  for (auto* earlier : pool.waiting) {
    if (earlier == this) break;
    if (earlier->bypassed < pool.options.parallel) ++earlier->bypassed;
  }
  std::erase(pool.waiting, this);
  if (!admin) {
    auto& chosen = pool.pick(*this);
    chosen.active_key = key;
    slot = &chosen;
    slot->busy = true;
    ++pool.active;
  }
  wait_seconds = seconds(start);
}

EnginePool::Ticket::~Ticket() {
  std::lock_guard guard(pool.lock);
  release_source();
  if (!admin) {
    auto& totals = pool.totals;
    if (!completed) ++totals.incomplete;
    if (--totals.outstanding == 0) totals.busy += seconds(totals.since);
  }
  std::erase(pool.waiting, this);
  if (slot) {
    slot->last_use = ++pool.serial;
    slot->active_key.clear();
    slot->phase = Slot::Private;
    slot->busy = false;
    --pool.active;
  }
  if (pool.preparing == this) pool.preparing = nullptr;
  pool.batcher.set_clients(pool.active + int(pool.waiting.size()));
  pool.last_use = Clock::now();
  pool.changed.notify_all();
}

void EnginePool::publish(Slot& s) {
  Snapshot snap;
  if (s.engine) {
    auto& r = *s.engine;
    snap = {r.position(),          r.ram_tokens(),        r.kv_bytes(), r.checkpoint_bytes(),
            r.ram_bytes(),         r.host_window_bytes(), true,         bool(s.runner->drafter),
            s.runner->draft_failed};
  }
  std::lock_guard guard(lock);
  s.stats = snap;
  vision = models && models->has_vision;
}

void EnginePool::publish_ram() {
  size_t bytes = 0;
  int longest = 0;
  for (auto& item : parked) {
    bytes += item.data->bytes();
    longest = std::max(longest, item.data->tokens());
  }
  std::lock_guard guard(lock);
  parked_bytes = bytes;
  parked_count = parked.size();
  longest_parked = longest;
  idle_bytes = idle ? idle->bytes() : 0;
  idle_tokens = idle ? idle->tokens() : 0;
}

void EnginePool::create(Slot& s) {
  auto cfg = config;
  cfg.context = capacity.load();
  auto engine = std::make_unique<Runtime>(cfg, weights, &batcher);
  auto runner = std::make_unique<Generator>(*engine, tok, models);
  if (!weights) weights = engine->weights();
  s.engine = std::move(engine);
  s.runner = std::move(runner);
  publish(s);
}

void EnginePool::load() {
  if (weights) return;
  state = Loading;
  auto start = Clock::now();
  try {
    std::osyncstream(std::cerr) << "Loading " << config.model_id() << " with " << capacity.load()
                                << " tokens...\n";
    models = std::make_shared<AuxiliaryModels>();
    Slot& first = slots[0];
    create(first);
    if (idle) {
      try {
        first.engine->resume_idle(*idle);
        first.key = std::move(idle_key);
      } catch (const std::exception& e) {
        first.engine->reset();
        std::cerr << "Could not restore idle prefix. " << e.what() << '\n';
      }
      idle.reset();
      publish(first);
      publish_ram();
    }
    std::osyncstream(std::cerr) << config.model_id() << " loaded on " << first.engine->memory().device
                                << " in " << seconds(start) << " s.\n";
    state = Loaded;
    std::lock_guard guard(lock);
    last_use = Clock::now();
  } catch (...) {
    retire(slots[0]);
    models.reset();
    weights.reset();
    state = Unloaded;
    throw;
  }
}

void EnginePool::park(Slot& s) {
  if (s.key.empty() || !options.ram_slots || !s.engine) return;
  if (auto snapshot = s.engine->park()) {
    if (int(parked.size()) == options.ram_slots) parked.pop_back();
    parked.push_front({s.key, std::move(snapshot)});
    publish_ram();
    std::lock_guard guard(lock);
    ++evictions;
  }
}

void EnginePool::retire(Slot& s) {
  s.runner.reset();
  s.engine.reset();
  s.key.clear();
  s.hint = 0;
  {
    std::lock_guard guard(lock);
    s.last_use = 0;
  }
  publish(s);
}

// Only the preparing ticket can evict or create slots. If the remaining
// memory belongs to running requests, wait for one to finish. Never release
// pages underneath a running CUDA graph.
void EnginePool::Ticket::make_room(size_t bytes, const Cancel& cancel) {
  for (;;) {
    if (cancel()) throw Cancelled();
    // Read the outstanding promise first. An active decoder consumes its
    // promise only after its new pages have actually been mapped.
    size_t held = pool.batcher.reserved();
    size_t free = free_bytes();
    free -= std::min(free, held);
    if (free >= bytes + 448 * MiB) return;
    // Media requests run exclusively. A text request can give back the
    // encoder weights without invalidating any cached visual positions.
    // Prefer that to evicting an entire conversation or blocking a caller.
    if (!exclusive && pool.models->has_vision) {
      std::lock_guard guard(pool.models->vision_lock);
      pool.models->vision.reset();
      pool.models->has_vision = false;
      publish();
      continue;
    }
    Slot* victim = nullptr;
    {
      std::unique_lock guard(pool.lock);
      for (auto& s : pool.slots) {
        if (!s.busy && s.stats.present && (!victim || s.last_use < victim->last_use)) victim = &s;
      }
      if (!victim) {
        if (pool.active == pool.memory_waiting + 1) {
          // A set of memory waiters must never wait for one another.
          if (free >= bytes) return;
          throw HttpError(
              503, "Insufficient GPU memory for this request. Reduce its context or output budget.");
        }
        // Keep ownership of our slot and session. Give an unrelated,
        // smaller request a chance to use another slot while we wait.
        // Acquire exclusive admission again before examining memory.
        auto start = Clock::now();
        auto epoch = pool.serial;
        ++pool.memory_waiting;
        pool.preparing = nullptr;
        pool.changed.notify_all();
        pool.changed.wait_for(guard, 100ms, [&] { return pool.serial != epoch; });
        ++pool.retrying;
        pool.changed.wait(guard, [&] { return !pool.preparing; });
        --pool.retrying;
        --pool.memory_waiting;
        pool.preparing = this;
        memory_wait_seconds += seconds(start);
        continue;
      }
    }
    pool.park(*victim);
    pool.retire(*victim);
  }
}

Generator& EnginePool::Ticket::start(const Cancel& cancel) {
  wait(cancel);
  if (cancel()) throw Cancelled();
  if (!pool.weights) {
    auto start = Clock::now();
    pool.load();
    load_seconds = seconds(start);
  }
  // Take a parked hit out of the LRU before making room. Even a single
  // RAM slot must support switching A -> B -> A without losing A.
  if (!key.empty()) {
    auto it = std::find_if(pool.parked.begin(), pool.parked.end(),
                           [&](const Parked& item) { return item.key == key; });
    if (it != pool.parked.end()) {
      prior = std::move(it->data);
      pool.parked.erase(it);
      pool.publish_ram();
    }
  }
  if (slot->key != key && slot->engine) {
    pool.park(*slot);
    // When all other slots are busy, the last branch can take over the
    // idle source. Never inherit the old completion or a visual prompt.
    inherited =
        !exclusive && !prior && !source.empty() && source == slot->key && slot->engine->retain_prompt();
    if (inherited)
      slot->runner->clear_session();
    else
      slot->runner->clear();
  }
  if (!slot->engine) {
    // Only the first slot owns the projection workspace. The local
    // sliding caches, sampling and input buffers remain per session.
    size_t fixed = 208 * MiB + (pool.config.paged_kv ? 0 : size_t(pool.capacity.load()) * 4160);
    make_room(fixed + (pool.config.draft != "off" ? (FeaturesMiB + AssistantMiB) * MiB : 0), cancel);
    pool.create(*slot);
  }
  slot->key = key;
  slot->hint = hint;
  if (exclusive && !pool.models->has_vision) make_room(2100 * MiB, cancel);
  publish();
  return *slot->runner;
}

PrefixSources EnginePool::Ticket::sources() {
  PrefixSources result;
  result.inherited = inherited;
  resuming = bool(prior);
  result.parked = std::move(prior);
  if (!exclusive && !source.empty() && !resuming && !slot->engine->position()) {
    // Preparation is serialized. Idle slots remain idle until reserve().
    // An active source can pause at a committed decode boundary for the
    // prefix copy only. Never hold it while waiting on memory admission.
    std::unique_lock guard(pool.lock);
    for (auto& s : pool.slots) {
      if (s.phase == Slot::Decode && s.active_key == source) {
        borrowed = &s;
        s.requested = true;
        pool.changed.wait_for(guard, 300ms, [&] { return !s.busy || s.paused; });
        if (s.paused) {
          result.peer = s.engine.get();
          live_source = true;
          break;
        }
        // A client blocked on its network connection must not stall the
        // queue indefinitely. The source may also have just finished.
        release_source();
      }
      if (!s.busy && s.key == source) {
        result.peer = s.engine.get();
        break;
      }
    }
  }
  return result;
}

void EnginePool::Ticket::share_point() {
  if (!slot->requested.load(std::memory_order_relaxed)) return;
  std::unique_lock guard(pool.lock);
  slot->paused = true;
  pool.changed.notify_all();
  pool.changed.wait(guard, [&] { return !slot->requested; });
  slot->paused = false;
}

// Called under pool.lock. A failed or cancelled branch also releases
// the paused source via the ticket destructor.
void EnginePool::Ticket::release_source() {
  if (!borrowed) return;
  borrowed->requested = false;
  borrowed = nullptr;
  pool.changed.notify_all();
}

void EnginePool::Ticket::reserve(int prefix, int prompt, int rows, const Cancel& cancel) {
  if (borrowed) {
    std::lock_guard guard(pool.lock);
    release_source();
  }
  auto& engine = *slot->engine;
  size_t needed = engine.write_budget(prefix, rows);
  if (pool.models->has_draft && !slot->runner->drafter) {
    needed += AssistantMiB * MiB;
    std::lock_guard guard(pool.models->draft_lock);
    if (pool.models->pending.wait_for(0s) != std::future_status::ready) needed += 1700 * MiB;
  }
  make_room(needed, cancel);
  engine.prepare_writes(prefix);
  try {
    engine.reserve_kv(prompt);
  } catch (...) {
    // Early edits can detach pages that belonged to the old tail.
    if (engine.position() > prefix) engine.reset();
    throw;
  }
  engine.reserve_output(rows);
  publish();
  std::lock_guard guard(pool.lock);
  pool.peak = std::max(pool.peak, pool.active);
  if (!exclusive && !key.empty() && pool.config.paged_kv && prompt >= 8192) slot->phase = Slot::Prefill;
  if (!exclusive) pool.preparing = nullptr;
  pool.changed.notify_all();
}

void EnginePool::Ticket::publish(bool decoding) {
  if (slot) pool.publish(*slot);
  if (decoding) {
    std::lock_guard guard(pool.lock);
    if (slot->phase == Slot::Prefill) {
      slot->phase = Slot::Decode;
      pool.changed.notify_all();
    }
  }
}

void EnginePool::Ticket::finish() {
  slot->engine->finish_request();
  if (resuming && slot->engine->restored_from_ram()) {
    std::lock_guard guard(pool.lock);
    ++pool.restores;
    resuming = false;
  }
  publish();
}

void EnginePool::Ticket::complete(const Result& r) {
  // Count only responses for which the final write succeeded. An aborted
  // stream contributes to busy time but has no final usage event.
  std::lock_guard guard(pool.lock);
  auto& totals = pool.totals;
  ++totals.completed;
  totals.input += r.prompt;
  totals.cached += r.cached;
  totals.forked += r.forked;
  totals.output += r.generated;
  totals.reasoning += r.internal;
  completed = true;
}

void EnginePool::Ticket::abort() noexcept {
  if (!slot || !slot->engine) return;
  if (borrowed) {
    std::lock_guard guard(pool.lock);
    release_source();
  }
  try {
    // A disconnect may occur during prefill, before remember_prompt()
    // would release its workspace. Keep only the committed prefix.
    finish();
  } catch (const std::exception& e) {
    std::osyncstream(std::cerr) << "Request cleanup failed. " << e.what() << '\n';
  }
}

void EnginePool::unload(bool automatic) {
  state = Releasing;
  idle.reset();
  idle_key.clear();
  parked.clear();
  if (automatic && config.idle_cache) {
    auto& latest = *std::max_element(slots.begin(), slots.end(), [](const auto& a, const auto& b) {
      return a.last_use < b.last_use;
    });
    if (latest.engine) {
      try {
        idle = latest.engine->save_idle();
        if (idle) idle_key = latest.key;
      } catch (const std::exception& e) {
        std::cerr << "Could not save idle prefix. " << e.what() << '\n';
      }
    }
  }
  publish_ram();
  batcher.clear_graphs();
  for (auto& slot : slots) retire(slot);
  models.reset();
  weights.reset();
  {
    std::lock_guard guard(lock);
    vision = false;
  }
  auto rc = cudaDeviceReset();
  state = Unloaded;
  GPU(rc);
}

void EnginePool::control(const Json& request, const Cancel& cancel) {
  const auto& action = request.at("action").as_string();
  Ticket ticket(*this);
  ticket.wait(cancel);
  if (cancel()) throw Cancelled();
  if (action == "load") {
    load();
  } else if (action == "unload") {
    unload();
  } else if (action == "clear") {
    idle.reset();
    idle_key.clear();
    parked.clear();
    publish_ram();
    for (auto& s : slots) {
      if (!s.runner) continue;
      s.runner->clear();
      s.key.clear();
      s.hint = 0;
      publish(s);
    }
  } else if (action == "context") {
    int next = request.at("context").get<int>();
    check(next > 0 && next <= MaxContext, "Context must be between 1 and 1048576");
    if (next != capacity.load()) {
      // Fixed allocations need a second copy while resizing. Retire idle
      // auxiliary slots first. Paged caches retain their virtual addresses.
      if (!config.paged_kv) {
        batcher.clear_graphs();
        for (size_t i = 1; i < slots.size(); ++i) {
          park(slots[i]);
          retire(slots[i]);
        }
      }
      for (auto& s : slots) {
        if (!s.engine) continue;
        bool fits = s.engine->position() <= next;
        s.engine->resize_context(next);
        if (!fits) s.runner->clear_session();
        publish(s);
      }
      if (idle && idle->tokens() > next) {
        idle.reset();
        idle_key.clear();
      }
      parked.remove_if([&](const Parked& item) { return item.data->tokens() > next; });
      publish_ram();
      capacity = next;
    }
  } else {
    throw HttpError(400, "Unknown engine action");
  }
  std::osyncstream(std::cerr) << "POST /api/engine " << action << "  context " << capacity.load()
                              << '\n';
}

void EnginePool::release_if_idle() {
  if (!options.idle_timeout || state != Loaded) return;
  {
    std::lock_guard guard(lock);
    if (active || preparing || !waiting.empty() || state != Loaded ||
        seconds(last_use) < options.idle_timeout)
      return;
    state = Releasing;
  }
  try {
    unload(true);
    std::cerr << "Idle timeout reached. GPU memory released.\n";
  } catch (...) {
    state = Unloaded;
    changed.notify_all();
    throw;
  }
  changed.notify_all();
}

void EnginePool::report(Json& out) {
  std::lock_guard guard(lock);
  const Slot* last = nullptr;
  size_t kv = 0, checkpoints = 0, spares = 0, windows = 0;
  int spare_tokens = 0, longest = std::max(idle_tokens, longest_parked);
  bool draft = false, failed = false;
  Json detail = Json::array();
  for (int i = 0; i < options.parallel; ++i) {
    auto& s = slots[i];
    const auto& snap = s.stats;
    if (!snap.present && !s.busy) continue;
    if (!last || s.last_use > last->last_use || s.busy) last = &s;
    kv += snap.kv;
    checkpoints += snap.checkpoints;
    spares += snap.spare_bytes;
    windows += snap.host_window;
    spare_tokens += snap.spare;
    longest = std::max({longest, snap.position, snap.spare});
    draft |= snap.draft;
    failed |= snap.failed;
    detail.push_back(Json{{"slot", i},
                          {"active", s.busy},
                          {"cached_tokens", snap.position},
                          {"kv_bytes", int64_t(snap.kv)}});
  }
  static const char* names[] = {"unloaded", "loading", "loaded", "unloading"};
  out["context"] = capacity.load();
  out["state"] = names[state.load()];
  out["slots"] = std::move(detail);
  out["parallel"] = options.parallel;
  out["queue_limit"] = options.queue_limit;
  out["active"] = active;
  out["memory_waiting"] = memory_waiting;
  out["waiting"] = int(waiting.size());
  out["waiting_for_source"] = int(std::count_if(waiting.begin(), waiting.end(),
                                                [](const Ticket* t) { return t->awaiting_source(); }));
  out["queued"] = active + int(waiting.size());
  auto busy = totals.busy + (totals.outstanding ? seconds(totals.since) : 0.);
  out["totals"] = Json{{"completed", totals.completed},
                       {"incomplete", totals.incomplete},
                       {"queue_full", totals.rejected},
                       {"prompt_tokens", totals.input},
                       {"cached_tokens", totals.cached},
                       {"forked_tokens", totals.forked},
                       {"completion_tokens", totals.output},
                       {"reasoning_tokens", totals.reasoning},
                       {"busy_ms", busy * 1000},
                       {"tokens_per_busy_second", busy > 0 ? totals.output / busy : 0.}};
  out["peak_active"] = peak;
  out["decoding"] = batcher.decoders();
  out["priority_steps"] = int64_t(batcher.priority_steps());
  out["ready_steps"] = int(batcher.ready_steps());
  out["batches"] = int64_t(batcher.batches());
  out["batched_sequences"] = int64_t(batcher.sequences());
  out["draft_batches"] = int64_t(batcher.draft_batches());
  out["batched_proposals"] = int64_t(batcher.draft_sequences());
  out["peak_batch"] = batcher.peak();
  out["paged_kv"] = config.paged_kv;
  out["kv_bytes"] = int64_t(kv);
  auto shared = std::min(kv, batcher.shared_kv());
  out["shared_kv_bytes"] = int64_t(shared);
  out["physical_kv_bytes"] = int64_t(kv - shared);
  out["reserved_kv_bytes"] = int64_t(batcher.reserved());
  out["cached_tokens"] = last ? last->stats.position : 0;
  out["largest_cached_tokens"] = longest;
  out["checkpoint_bytes"] = int64_t(checkpoints);
  out["host_window_bytes"] = int64_t(windows);
  out["ram_slots"] = options.ram_slots;
  out["parked_sessions"] = parked_count;
  out["parked_bytes"] = int64_t(parked_bytes);
  out["session_evictions"] = int64_t(evictions);
  out["session_restores"] = int64_t(restores);
  out["ram_cache_tokens"] = spare_tokens;
  out["ram_cache_bytes"] = int64_t(spares);
  out["idle_cache_tokens"] = idle_tokens;
  out["idle_cache_bytes"] = int64_t(idle_bytes);
  out["vision_loaded"] = vision;
  out["draft_loaded"] = draft;
  out["draft_available"] =
      !failed && config.draft != "off" && config.batch >= BlockSize && has_draft_checkpoint(config.draft_root);
}

}  // namespace glimmer
