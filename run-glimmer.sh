#!/usr/bin/env bash
# No startup files or services are installed. Manage only this directory's server.
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")" && pwd -P)"
build="$root/build"
exe="$build/glimmer"
pidfile="$build/server.pid"
log="$build/server.log"
mkdir -p "$build"

build_glimmer() {
    if [[ ! -f "$build/build.ninja" ]]; then
        cmake -S "$root" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release >&2
    fi
    cmake --build "$build" --target glimmer --parallel 8 -- --quiet >&2
}

process_matches() {
    local path now
    [[ "$pid" =~ ^[1-9][0-9]*$ && "$born" =~ ^[0-9]+$ ]] || return 1
    path=$(readlink -- "/proc/$pid/exe") || return 1
    # A local rebuild can replace the executable while the old process runs.
    [[ "$path" == "$exe" || "$path" == "$exe (deleted)" ]] || return 1
    now=$(awk '{print $22}' "/proc/$pid/stat" 2>/dev/null) || return 1
    [[ "$now" == "$born" ]]
}

server_running() {
    [[ -s "$pidfile" ]] && read -r pid born port host < "$pidfile" && process_matches
}

set_address() {
    host=${host:-127.0.0.1} # Older PID files only had the port.
    if [[ "$host" == localhost ]]; then host=127.0.0.1; fi
    if [[ ! "$host" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]]; then
        echo "Use an IPv4 address for --host." >&2
        exit 2
    fi
    if [[ ! "$port" =~ ^[1-9][0-9]{0,4}$ ]] || ((port>65535)); then
        echo "Specify a port from 1 to 65535." >&2
        exit 2
    fi
    local target="$host"
    if [[ "$host" == 0.0.0.0 ]]; then target=127.0.0.1; fi
    base="http://$target:$port"
}

ready() {
    state=$(curl --noproxy '*' --fail --silent --max-time 2 "$base/health") || return 1
    [[ "$state" == *"\"pid\":$pid,"* || "$state" == *"\"pid\":$pid}"* ]] && process_matches
}

show_logs() {
    # A log viewer must never block status, stop or a new launch.
    exec 9>&-
    if [[ "$follow" == yes ]]; then
        printf 'Following %s. Ctrl+C closes the log view and leaves the server running.\n' "$log"
        exec tail -n 50 --pid="$pid" -f -s 0.2 -- "$log"
    fi
    tail -n 30 -- "$log"
    printf 'Live logs with ./run-glimmer.sh logs\n'
}

record_pid() {
    born=$(awk '{print $22}' "/proc/$pid/stat") || { cat "$log" >&2; exit 1; }
    printf '%s %s %s %s\n' "$pid" "$born" "$port" "$host" > "$pidfile"
}

case "${1:-}" in
    ""|--host|--port|--context|--parallel|--queue|--ram-slots|--ram-cache|--idle-cache|--no-paged-kv|--fast-prefill|--no-fast-prefill|--start-unloaded|--idle-timeout|--gguf|--model|-m|--mmproj|--draft-model|--draft)
        set -- serve "$@" ;;
esac
action=$1
shift
follow=no
case "$action" in
    serve|web|start|stop|status|logs|load|unload|clear|context)
        if [[ -t 1 || "$action" == logs ]]; then follow=yes; fi
        if [[ "$action" == start ]]; then
            options=()
            for arg in "$@"; do
                if [[ "$arg" == --detach ]]; then follow=no; else options+=("$arg"); fi
            done
            set -- "${options[@]}"
        fi
        umask 077
        exec 9>"$build/server.lock"
        flock -w 120 9
        ;;
    report) exec python3 -B "$root/tools/session_report.py" "$@" ;;
    help|-h|--help)
        cat <<'HELP'
  ./run-glimmer.sh                       Serve on 0.0.0.0:8080, 256K, fast prefill, live logs
  ./run-glimmer.sh --context 1M          Serve with a 1,048,576-token context limit
  ./run-glimmer.sh --parallel 2 --queue 3   Two active text sessions, three waiting
  ./run-glimmer.sh start [--detach]      Background server, follow logs in a terminal unless detached
  ./run-glimmer.sh logs                  Follow server logs
  ./run-glimmer.sh report                Summarize speed, cache hits and wait times in the log
  ./run-glimmer.sh report --by-context   Group rates and median delays by prompt size
  ./run-glimmer.sh context 256K|1M        Resize the context while running
  ./run-glimmer.sh status | stop          Check or stop this server
  ./run-glimmer.sh load | unload | clear  Manage the model and cache

There is no authentication. Use --host 127.0.0.1 for local access only.

HELP
        build_glimmer
        exec "$exe" --help
        ;;
    *) build_glimmer; exec "$exe" "$action" "$@" ;;
esac

if server_running; then
    case "$action" in
        stop)
            kill -TERM "$pid"
            for ((i=0; i<200; ++i)); do
                if ! process_matches; then
                    : > "$pidfile"
                    echo "Glimmer stopped."
                    exit 0
                fi
                sleep .1
            done
            echo "Glimmer is still finishing a request. Check ./run-glimmer.sh status." >&2
            exit 1
            ;;
        logs) show_logs; exit 0 ;;
    esac
    set_address
    if ! ready; then
        echo "Glimmer PID $pid exists but $base/health did not confirm readiness." >&2
        tail -n 20 -- "$log" >&2
        exit 1
    fi
    printf 'Glimmer is listening on %s:%s (PID %s)   API %s/v1\n' "$host" "$port" "$pid" "$base"
    if [[ "$state" == *'"state":"unloaded"'* ]]; then
        echo "Model unloaded. The next inference request will load the weights."
    fi
    case "$action" in
        status) printf '%s\n' "$state"; exit 0 ;;
        start|serve|web)
            if (($#)); then echo "Already running. Stop first to apply new options."; fi
            show_logs
            exit 0
            ;;
        context)
            case "${1:-}" in
                1M|1m|1048576) capacity=1048576 ;;
                256K|256k|262144) capacity=262144 ;;
                *) echo "Use ./run-glimmer.sh context 256K or 1M." >&2; exit 2 ;;
            esac
            data="{\"action\":\"context\",\"context\":$capacity}"
            ;;
        load|unload|clear) data="{\"action\":\"$action\"}" ;;
    esac
    curl --noproxy '*' --silent --show-error --fail-with-body \
        -H 'Content-Type: application/json' --data "$data" "$base/api/engine"
    printf '\n'
    exit 0
fi

case "$action" in
    start|serve|web) ;;
    stop) echo "Glimmer is already stopped."; exit 0 ;;
    logs) if [[ -f "$log" ]]; then tail -n 50 -- "$log"; fi; echo "Glimmer is stopped."; exit 0 ;;
    *) echo "No Glimmer server is running from this directory." >&2; exit 1 ;;
esac

host=0.0.0.0
port=8080
previous=''
for argument in "$@"; do
    case "$previous" in
        --host) host=$argument ;;
        --port) port=$argument ;;
    esac
    previous=$argument
done
set_address
build_glimmer
if [[ "$action" != start ]]; then
    pid=$$
    record_pid
    exec 9>&-
    exec "$exe" serve "$@" > >(tee -i "$log") 2>&1
fi

printf 'Starting Glimmer on %s:%s. Waiting for the API...\n' "$host" "$port"
nohup setsid "$exe" serve "$@" 9>&- </dev/null >"$log" 2>&1 &
pid=$!
record_pid
deadline=$((SECONDS + 90))
while ((SECONDS < deadline)); do
    if ! kill -0 "$pid" 2>/dev/null; then
        : > "$pidfile"
        cat "$log" >&2
        exit 1
    fi
    if ready; then
        show_logs
        exit 0
    fi
    sleep .1
done
echo "Glimmer PID $pid has not reported ready. Check $log" >&2
tail -n 20 -- "$log" >&2
exit 1
