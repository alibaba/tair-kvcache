#!/bin/bash

set -x

SCRIPT_PATH=$(readlink -f "$0")
SCRIPT_DIR=$(dirname "$SCRIPT_PATH")
ROOT_PATH=${SCRIPT_DIR%/bin}
KVCM_OPS_WHEEL_PATH=$ROOT_PATH/kvcm_ops-0.1.0-py3-none-any.whl
# Hippo may put the system Python ahead of the image's ac2 environment.
PYTHON_BIN=python3
if [ -x "/opt/ac2/bin/python3" ]; then
    PYTHON_BIN="/opt/ac2/bin/python3"
fi
BINARY_PATH=$ROOT_PATH/bin
CONFIG_PATH=$ROOT_PATH/etc
DEFAULT_SERVER_CONFIG=$CONFIG_PATH/default_server_config.conf
DEFAULT_LOGGER_CONFIG=$CONFIG_PATH/default_logger_config.conf
HOME_ADMIN_LOGGER_CONFIG=$CONFIG_PATH/home_admin_logger_config.conf
KVCM_LOG_TARGET_DIR=/home/admin/logs/kvcm
PROXY_SERVER_CONFIG=${KVCM_PROXY_CONFIG_FILE:-$CONFIG_PATH/default_proxy_config.conf}
PROXY_LOGGER_CONFIG=$CONFIG_PATH/proxy_logger_config.conf
PROXY_LOG_TARGET_DIR=/home/admin/logs/kvcm-proxy
LOGGER_CONFIG=$DEFAULT_LOGGER_CONFIG
BINARY=$BINARY_PATH/kv_cache_manager_bin
BOOTSTRAP_RETRY_INTERVAL_SECONDS=5
BOOTSTRAP_MAX_RETRIES=2
BOOTSTRAP_FOLLOWER_EXIT_CODE=2
ADMIN_URL=""
server_pid=""
proxy_pid=""
bootstrap_pid=""
LAUNCH_WORKER_TYPE=""
shutdown_requested=0
shutdown_signal=""

function configure_jemalloc() {
    if [ "${KVCM_USE_JEMALLOC:-1}" = "0" ]; then
        echo "jemalloc disabled by KVCM_USE_JEMALLOC=0"
        return 0
    fi

    local arch
    arch=$(uname -m)
    local candidates=()
    if [ -n "${KVCM_JEMALLOC_PATH:-}" ]; then
        candidates+=("$KVCM_JEMALLOC_PATH")
    fi
    case "$arch" in
        x86_64 | amd64)
            candidates+=(
                "/usr/lib/x86_64-linux-gnu/libjemalloc.so.2"
                "/usr/lib64/libjemalloc.so.2"
            )
            ;;
        aarch64 | arm64)
            candidates+=(
                "/usr/lib/aarch64-linux-gnu/libjemalloc.so.2"
                "/usr/lib64/libjemalloc.so.2"
            )
            ;;
        *)
            echo "unsupported architecture for jemalloc auto-detection: $arch" >&2
            return 0
            ;;
    esac

    local jemalloc_path=""
    local candidate
    for candidate in "${candidates[@]}"; do
        if [ -r "$candidate" ]; then
            jemalloc_path=$candidate
            break
        fi
    done
    if [ -z "$jemalloc_path" ]; then
        echo "jemalloc library not found for architecture $arch; continue with the default allocator" >&2
        return 0
    fi

    case ":${LD_PRELOAD// /:}:" in
        *":$jemalloc_path:"*) ;;
        *) export LD_PRELOAD="$jemalloc_path${LD_PRELOAD:+:$LD_PRELOAD}" ;;
    esac
    echo "jemalloc enabled: LD_PRELOAD=$LD_PRELOAD MALLOC_CONF=${MALLOC_CONF:-<unset>}"
}

function install_kvcm_ops() {
    if "$PYTHON_BIN" -c 'import kvcm_ops.kvcm.bootstrap, requests' > /dev/null 2>&1; then
        echo "kvcm_ops and its dependencies are already installed"
        return 0
    fi
    # Older CLI wheels also use version 0.1.0 but do not contain bootstrap.
    "$PYTHON_BIN" -m pip install --force-reinstall "$KVCM_OPS_WHEEL_PATH"
}

function use_home_admin_logger_config_if_writable() {
    local probe_file
    local probe_content="kvcm-log-directory-check"
    local read_content
    local log_file
    local log_files=(
        "$KVCM_LOG_TARGET_DIR/kv_cache_manager.log"
        "$KVCM_LOG_TARGET_DIR/access.log"
        "$KVCM_LOG_TARGET_DIR/metrics.log"
        "$KVCM_LOG_TARGET_DIR/event_publisher.log"
    )

    if [ ! -r "$HOME_ADMIN_LOGGER_CONFIG" ]; then
        echo "logger config is not readable, use default config: $HOME_ADMIN_LOGGER_CONFIG" >&2
        return 1
    fi

    if ! mkdir -p "$KVCM_LOG_TARGET_DIR"; then
        echo "failed to create log directory, use default config: $KVCM_LOG_TARGET_DIR" >&2
        return 1
    fi

    for log_file in "${log_files[@]}"; do
        if [ -e "$log_file" ] && { [ ! -f "$log_file" ] || [ ! -w "$log_file" ]; }; then
            echo "log file is not writable, use default config: $log_file" >&2
            return 1
        fi
    done

    if ! probe_file=$(mktemp "$KVCM_LOG_TARGET_DIR/.kvcm-log-check.XXXXXX"); then
        echo "failed to create file in log directory, use default config: $KVCM_LOG_TARGET_DIR" >&2
        return 1
    fi

    if ! printf '%s\n' "$probe_content" > "$probe_file"; then
        echo "failed to write log directory, use default config: $KVCM_LOG_TARGET_DIR" >&2
        rm -f "$probe_file"
        return 1
    fi

    if ! IFS= read -r read_content < "$probe_file" || [ "$read_content" != "$probe_content" ]; then
        echo "failed to read log directory, use default config: $KVCM_LOG_TARGET_DIR" >&2
        rm -f "$probe_file"
        return 1
    fi

    if ! rm -f "$probe_file"; then
        echo "failed to remove probe file, use default config: $probe_file" >&2
        return 1
    fi

    LOGGER_CONFIG=$HOME_ADMIN_LOGGER_CONFIG
    echo "use logger config: $LOGGER_CONFIG"
}

function start_server() {
    echo "start server at: $BINARY"
    exec "$BINARY" -c "$DEFAULT_SERVER_CONFIG" -l "$LOGGER_CONFIG" "$@"
}

function resolve_server_setting() {
    local setting_key=$1
    local default_value=$2
    shift 2
    local config_file=$DEFAULT_SERVER_CONFIG
    local arg_setting=""
    local has_arg_setting=0
    local arg_value
    local arg
    local key
    local value
    local index
    local args=("$@")
    for ((index = 0; index < ${#args[@]}; index++)); do
        arg=${args[index]}
        case "$arg" in
            -c|--config_file)
                index=$((index + 1))
                config_file=${args[index]}
                ;;
            --config_file=*) config_file=${arg#*=} ;;
            -c?*) config_file=${arg#-c} ;;
            -e|--env)
                index=$((index + 1))
                arg_value=${args[index]}
                ;;
            --env=*) arg_value=${arg#*=} ;;
            -e?*) arg_value=${arg#-e} ;;
            *) continue ;;
        esac
        if [[ "$arg" == -e || "$arg" == --env || "$arg" == --env=* || "$arg" == -e?* ]]; then
            key=${arg_value%%=*}
            value=${arg_value#*=}
            # CommandArgs::ParseCmdLine keeps the first value for a repeated -e key.
            if [ "$key" = "$setting_key" ] && [ "$has_arg_setting" -eq 0 ]; then
                arg_setting=$value
                has_arg_setting=1
            fi
        fi
    done

    if [ ! -r "$config_file" ]; then
        echo "ERROR: cannot read KVCM config file: $config_file" >&2
        return 1
    fi
    local setting
    setting=$(awk -v selected_key="$setting_key" -v default_value="$default_value" '
        { sub(/#.*/, ""); split($0, setting, "=");
          key = setting[1]; value = setting[2];
          gsub(/^[[:space:]]+|[[:space:]]+$/, "", key);
          gsub(/^[[:space:]]+|[[:space:]]+$/, "", value);
          if (key == selected_key) { result = value; found = 1 } }
        END { print found ? result : default_value }
    ' "$config_file")
    if [ "$has_arg_setting" -eq 1 ]; then
        setting=$arg_setting
    fi
    local env_setting
    env_setting=$(printenv "$setting_key" 2>/dev/null || true)
    if [ -z "$env_setting" ]; then
        env_setting=$(printenv "${setting_key//./_}" 2>/dev/null || true)
    fi
    if [ -n "$env_setting" ]; then
        setting=$env_setting
    fi
    setting="${setting#"${setting%%[![:space:]]*}"}"
    setting="${setting%"${setting##*[![:space:]]}"}"
    printf '%s\n' "$setting"
}

function resolve_admin_url() {
    local port
    port=$(resolve_server_setting kvcm.service.admin_http_port 0 "$@") || return 1
    port=${port//[[:space:]]/}
    if [[ ! "$port" =~ ^[0-9]+$ ]] || ((10#$port < 1 || 10#$port > 65535)); then
        echo "ERROR: invalid kvcm.service.admin_http_port: $port" >&2
        return 1
    fi
    printf 'http://127.0.0.1:%d\n' "$((10#$port))"
}

function forward_signal() {
    local signal=$1
    local pid
    for pid in "$server_pid" "$proxy_pid"; do
        if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
            kill "-$signal" "$pid" 2>/dev/null || true
        fi
    done
}

function forward_bootstrap_signal() {
    local signal=$1
    if [ -n "$bootstrap_pid" ] && kill -0 "$bootstrap_pid" 2>/dev/null; then
        kill "-$signal" "$bootstrap_pid" 2>/dev/null || true
    fi
}

function handle_shutdown_signal() {
    local signal=$1
    shutdown_requested=1
    shutdown_signal=$signal
    forward_signal "$signal"
    forward_bootstrap_signal "$signal"
}

function wait_for_pid() {
    local pid=$1
    local child_status=0
    while true; do
        if wait "$pid"; then
            child_status=0
        else
            child_status=$?
        fi
        if ! kill -0 "$pid" 2>/dev/null; then
            return "$child_status"
        fi
    done
}

function wait_for_server() {
    if [ -z "$server_pid" ]; then
        return 0
    fi
    wait_for_pid "$server_pid"
}

function services_are_running() {
    [ "$shutdown_requested" -eq 0 ] &&
        kill -0 "$server_pid" 2>/dev/null &&
        { [ -z "$proxy_pid" ] || kill -0 "$proxy_pid" 2>/dev/null; }
}

function wait_for_admin_health() {
    while services_are_running; do
        if command -v curl >/dev/null 2>&1; then
            if curl -fsS --max-time 2 "$ADMIN_URL/api/healthy" >/dev/null 2>&1; then
                return 0
            fi
        elif "$PYTHON_BIN" -c 'import requests,sys; r=requests.get(sys.argv[1], timeout=2); sys.exit(0 if r.status_code == 200 else 1)' "$ADMIN_URL/api/healthy" >/dev/null 2>&1; then
            return 0
        fi
        sleep 1
    done
    return 1
}

function wait_for_bootstrap_retry() {
    local elapsed=0
    while [ "$elapsed" -lt "$BOOTSTRAP_RETRY_INTERVAL_SECONDS" ]; do
        if ! services_are_running; then
            return 1
        fi
        sleep 1
        elapsed=$((elapsed + 1))
    done
    return 0
}

function run_bootstrap_command() {
    local bootstrap_status=0
    "$PYTHON_BIN" -m kvcm_ops bootstrap --host "$ADMIN_URL" &
    bootstrap_pid=$!
    while services_are_running && kill -0 "$bootstrap_pid" 2>/dev/null; do
        sleep 1
    done
    if ! services_are_running; then
        forward_bootstrap_signal "${shutdown_signal:-TERM}"
    fi
    wait_for_pid "$bootstrap_pid" || bootstrap_status=$?
    bootstrap_pid=""
    return "$bootstrap_status"
}

function run_bootstrap_monitor() {
    if ! wait_for_admin_health; then
        return 0
    fi

    local retry_count=0
    while services_are_running; do
        local bootstrap_status=0
        run_bootstrap_command || bootstrap_status=$?
        if [ "$shutdown_requested" -eq 1 ]; then
            return 0
        fi
        if [ "$bootstrap_status" -eq 0 ]; then
            return 0
        fi
        if [ "$bootstrap_status" -eq "$BOOTSTRAP_FOLLOWER_EXIT_CODE" ]; then
            if ! wait_for_bootstrap_retry; then
                return 0
            fi
            continue
        fi
        if [ "$retry_count" -ge "$BOOTSTRAP_MAX_RETRIES" ]; then
            echo "ERROR: KVCM bootstrap failed after $BOOTSTRAP_MAX_RETRIES retries; automatic bootstrap stopped and KVCM remains running" >&2
            return 0
        fi
        retry_count=$((retry_count + 1))
        echo "ERROR: KVCM bootstrap failed; retry $retry_count/$BOOTSTRAP_MAX_RETRIES in $BOOTSTRAP_RETRY_INTERVAL_SECONDS seconds" >&2
        if ! wait_for_bootstrap_retry; then
            return 0
        fi
    done
}

function launch_server() {
    start_server "$@" &
    server_pid=$!
}

function prepare_proxy() {
    PROXY_SERVER_CONFIG=$(readlink -f "$PROXY_SERVER_CONFIG") || return 1
    PROXY_LOGGER_CONFIG=$(readlink -f "$PROXY_LOGGER_CONFIG") || return 1
    if [ ! -r "$PROXY_SERVER_CONFIG" ] || [ ! -r "$PROXY_LOGGER_CONFIG" ]; then
        echo "ERROR: Proxy config or logger config is not readable" >&2
        return 1
    fi
    mkdir -p "$PROXY_LOG_TARGET_DIR" || return 1
    PROXY_LOG_TARGET_DIR=$(readlink -f "$PROXY_LOG_TARGET_DIR") || return 1
    local port
    for port in "${KVCM_PROXY_RPC_PORT:-}" "${KVCM_PROXY_HTTP_PORT:-}"; do
        if [ -n "$port" ] && { [[ ! "$port" =~ ^[0-9]{1,5}$ ]] || ((10#$port < 1 || 10#$port > 65535)); }; then
            echo "ERROR: invalid Proxy port override: $port" >&2
            return 1
        fi
    done
}

function start_proxy() {
    local args=("$@")
    local index arg path
    # Resolve caller-supplied config paths before changing the Proxy work directory.
    for ((index = 0; index < ${#args[@]}; index++)); do
        arg=${args[index]}
        case "$arg" in
            -c|--config_file|-l|--log_config_file)
                index=$((index + 1))
                args[index]=$(readlink -f "${args[index]}") || return 1
                ;;
            --config_file=*|--log_config_file=*)
                path=$(readlink -f "${arg#*=}") || return 1
                args[index]="${arg%%=*}=$path"
                ;;
            -c?*|-l?*)
                path=$(readlink -f "${arg:2}") || return 1
                args[index]="${arg:0:2}$path"
                ;;
        esac
    done
    local environment=(-u kvcm.service.worker_type -u kvcm_service_worker_type)
    # A colocated Proxy has its own config; container ports belong to KVCM.
    if [ "$LAUNCH_WORKER_TYPE" = "kvcm" ] || [ -n "${KVCM_PROXY_RPC_PORT:-}" ]; then
        environment+=(-u kvcm.service.rpc_port -u kvcm_service_rpc_port)
    fi
    if [ "$LAUNCH_WORKER_TYPE" = "kvcm" ] || [ -n "${KVCM_PROXY_HTTP_PORT:-}" ]; then
        environment+=(-u kvcm.service.http_port -u kvcm_service_http_port)
    fi
    environment+=(kvcm_service_worker_type=proxy)
    if [ -n "${KVCM_PROXY_RPC_PORT:-}" ]; then
        environment+=("kvcm_service_rpc_port=$KVCM_PROXY_RPC_PORT")
    fi
    if [ -n "${KVCM_PROXY_HTTP_PORT:-}" ]; then
        environment+=("kvcm_service_http_port=$KVCM_PROXY_HTTP_PORT")
    fi
    cd "$PROXY_LOG_TARGET_DIR" || return 1
    exec env "${environment[@]}" "$BINARY" -c "$PROXY_SERVER_CONFIG" -l "$PROXY_LOGGER_CONFIG" "${args[@]}"
}

function launch_proxy() {
    start_proxy "$@" &
    proxy_pid=$!
}

function wait_for_services() {
    # Bootstrap supervises both services during its synchronous flow. Continue
    # the same supervision after bootstrap has completed.
    while kill -0 "$server_pid" 2>/dev/null && kill -0 "$proxy_pid" 2>/dev/null; do
        [ "$shutdown_requested" -eq 0 ] || break
        sleep 1
    done
    local status=1
    if [ "$shutdown_requested" -eq 1 ]; then
        status=0
    fi
    forward_signal "${shutdown_signal:-TERM}"
    forward_bootstrap_signal "${shutdown_signal:-TERM}"
    wait_for_pid "$server_pid" || true
    wait_for_pid "$proxy_pid" || true
    return "$status"
}

function main() {
    configure_jemalloc
    LAUNCH_WORKER_TYPE=$(resolve_server_setting kvcm.service.worker_type kvcm "$@") || return 1
    case "$LAUNCH_WORKER_TYPE" in
        kvcm|proxy) ;;
        *) echo "ERROR: invalid kvcm.service.worker_type: $LAUNCH_WORKER_TYPE" >&2; return 1 ;;
    esac
    if [ "$LAUNCH_WORKER_TYPE" = "proxy" ]; then
        prepare_proxy || return 1
        trap 'handle_shutdown_signal TERM' TERM
        trap 'handle_shutdown_signal INT' INT
        launch_proxy "$@"
        if [ "$shutdown_requested" -eq 1 ]; then
            forward_signal "$shutdown_signal"
        fi
        wait_for_pid "$proxy_pid"
        return $?
    fi

    local enable_proxy=0
    case "${KVCM_ENABLE_PROXY:-0}" in
        0|false) ;;
        1|true) enable_proxy=1; prepare_proxy || return 1 ;;
        *) echo "ERROR: KVCM_ENABLE_PROXY must be 0/1 or false/true" >&2; return 1 ;;
    esac
    install_kvcm_ops
    use_home_admin_logger_config_if_writable || true
    ADMIN_URL=$(resolve_admin_url "$@") || return 1

    trap 'handle_shutdown_signal TERM' TERM
    trap 'handle_shutdown_signal INT' INT

    launch_server "$@"
    if [ "$shutdown_requested" -eq 1 ]; then
        local shutdown_status=0
        forward_signal "$shutdown_signal"
        wait_for_server || shutdown_status=$?
        return "$shutdown_status"
    fi

    if [ "$enable_proxy" -eq 1 ]; then
        launch_proxy
    fi
    run_bootstrap_monitor

    if [ "$enable_proxy" -eq 1 ]; then
        wait_for_services
        return $?
    fi
    local server_status=0
    wait_for_server || server_status=$?
    return "$server_status"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    main "$@"
fi
