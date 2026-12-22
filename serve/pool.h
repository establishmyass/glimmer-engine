#pragma once
#include <condition_variable>
#include <deque>
#include <list>

#include "server.h"

namespace glimmer {
// State transitions and admission are serialized, but a running sequence
// owns only its own slot. Queue locks are never held during CUDA work or I/O.
class EnginePool {
 public:
  using Cancel = std::function<bool()>;
  EnginePool(RuntimeConfig config, const Tokenizer& tokenizer, const ServerOptions& options);
  void load();
  void control(const Json& request, const Cancel& cancel);
  void release_if_idle();
  void report(Json& out);
  std::atomic<int> capacity;

 private:
  struct Snapshot {
    int position = 0, spare = 0;
    size_t kv = 0, checkpoints = 0, spare_bytes = 0, host_window = 0;
    bool present = false, draft = false, failed = false;
  };
  struct Slot {
    std::unique_ptr<Runtime> engine;
    std::unique_ptr<Generator> runner;
    std::string key, active_key;
    size_t hint = 0;
    uint64_t last_use = 0;
    bool busy = false;
    enum Phase { Private, Prefill, Decode } phase = Private;
    std::atomic<bool> requested{false};
    bool paused = false;
    Snapshot stats;
  };
  struct Parked {
    std::string key;
    std::unique_ptr<PromptSnapshot> data;
  };

 public:
  class Ticket {
    friend class EnginePool;
    EnginePool& pool;
    Slot* slot = nullptr;
    Slot* borrowed = nullptr;
    std::string key, source;
    size_t hint = 0;
    int bypassed = 0;
    std::unique_ptr<PromptSnapshot> prior;
    bool exclusive = false, admin = false, resuming = false, completed = false;
    bool inherited = false, long_text = false;
    bool awaiting_source() const;
    bool blocked() const;
    bool ready() const;
    void release_source();
    void wait(const Cancel& cancel);
    void make_room(size_t bytes, const Cancel& cancel);
    explicit Ticket(EnginePool& p);

   public:
    Ticket(EnginePool& p, const Json& request, std::string_view session, bool chat);
    Ticket(const Ticket&) = delete;
    ~Ticket();
    double load_seconds = 0, wait_seconds = 0, memory_wait_seconds = 0;
    bool live_source = false;
    int index() const { return int(slot - pool.slots.data()); }
    Generator& start(const Cancel& cancel);
    PrefixSources sources();
    void reserve(int prefix, int prompt, int rows, const Cancel& cancel);
    void publish(bool decoding = false);
    void share_point();
    void finish();
    void complete(const Result& result);
    void abort() noexcept;
  };

 private:
  enum State { Unloaded, Loading, Loaded, Releasing };
  std::atomic<State> state{Unloaded};
  RuntimeConfig config;
  const Tokenizer& tok;
  const ServerOptions options;
  Batcher batcher;
  std::shared_ptr<const Decoder> weights;
  std::shared_ptr<AuxiliaryModels> models;
  std::array<Slot, MaxParallel> slots;
  std::list<Parked> parked;
  std::unique_ptr<PromptSnapshot> idle;
  std::string idle_key;
  std::mutex lock;
  std::condition_variable changed;
  std::deque<Ticket*> waiting;
  Ticket* preparing = nullptr;
  int memory_waiting = 0, retrying = 0;
  int active = 0, peak = 0;
  // Accumulate the union of request intervals. Adding individual decode
  // times would count a shared GPU pass once per client.
  struct Totals {
    int outstanding = 0;
    int64_t completed = 0, incomplete = 0, rejected = 0;
    int64_t input = 0, cached = 0, forked = 0, output = 0, reasoning = 0;
    Clock::time_point since{};
    double busy = 0;
  } totals;
  uint64_t serial = 0;
  Clock::time_point last_use = Clock::now();
  size_t idle_bytes = 0, parked_bytes = 0;
  int idle_tokens = 0, parked_count = 0, longest_parked = 0;
  bool vision = false;
  uint64_t evictions = 0, restores = 0;

  void create(Slot& slot);
  void retire(Slot& slot);
  void park(Slot& slot);
  void publish(Slot& slot);
  void publish_ram();
  void unload(bool automatic = false);
  Slot& pick(const Ticket& ticket);
  bool in_use(const std::string& key) const;
  void enqueue(Ticket& ticket);
};
}  // namespace glimmer
