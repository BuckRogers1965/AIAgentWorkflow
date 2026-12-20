#!/usr/bin/env bash
# start_queue_stack.sh — Start the full queue system (flask agent service + queue server + dispatcher)
# Usage: ./start_queue_stack.sh [--port BASE_PORT] [--service TAG] [--no-dispatcher]
set -euo pipefail

# --- Defaults ---
BASE_PORT=5001
SERVICE_TAG=""
START_DISPATCHER=true
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV_DIR="$REPO_ROOT/.venv"
LOG_DIR="$REPO_ROOT/service_demos/queue/logs"

# --- Parse args ---
while [[ $# -gt 0 ]]; do
    case "$1" in
        --port) BASE_PORT="$2"; shift 2 ;;
        --service) SERVICE_TAG="$2"; shift 2 ;;
        --no-dispatcher) START_DISPATCHER=false; shift ;;
        -h|--help)
            echo "Usage: $0 [--port BASE_PORT] [--service TAG] [--no-dispatcher]"
            echo "  --port BASE_PORT    Base port for the stack (default: 5001)"
            echo "  --service TAG       Filter agents by web_services tag"
            echo "  --no-dispatcher     Start only flask service + queue server (no dispatcher)"
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

FLASK_PORT=$((BASE_PORT + 1))
QUEUE_PORT=$BASE_PORT

# --- Colors ---
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

log() { echo -e "${GREEN}[+]${NC} $*"; }
warn() { echo -e "${YELLOW}[!]${NC} $*"; }
err() { echo -e "${RED}[X]${NC} $*" >&2; }

# --- Check/create venv ---
if [[ ! -d "$VENV_DIR" ]]; then
    log "Creating virtual environment at $VENV_DIR"
    python3 -m venv "$VENV_DIR"
fi

PYTHON="$VENV_DIR/bin/python"
if [[ ! -x "$PYTHON" ]]; then
    err "Virtual environment not found or python not executable: $PYTHON"
    exit 1
fi

# --- Check/install dependencies ---
log "Checking Python dependencies..."
if ! "$PYTHON" -c "import flask, requests" 2>/dev/null; then
    warn "Installing dependencies in venv..."
    "$PYTHON" -m ensurepip --upgrade 2>/dev/null || true
    "$PYTHON" -m pip install --quiet flask requests watchdog croniter 2>/dev/null || {
        err "Failed to install dependencies. Try manually: $PYTHON -m pip install flask requests watchdog croniter"
        exit 1
    }
fi

# --- Create log directory ---
mkdir -p "$LOG_DIR"

# --- PID file for cleanup ---
PID_DIR="$LOG_DIR/pids"
mkdir -p "$PID_DIR"

cleanup() {
    log "Stopping queue stack..."
    for pidfile in "$PID_DIR"/*.pid; do
        if [[ -f "$pidfile" ]]; then
            pid=$(cat "$pidfile")
            if kill -0 "$pid" 2>/dev/null; then
                kill "$pid" 2>/dev/null || true
                log "Stopped process $pid"
            fi
            rm -f "$pidfile"
        fi
    done
}

trap cleanup EXIT INT TERM

# --- Start flask agent service ---
log "Starting flask agent service on port $FLASK_PORT..."
cd "$REPO_ROOT"
"$PYTHON" service_demos/flask_web_service.py \
    --config config.json \
    --lib-path . \
    --port "$FLASK_PORT" \
    --host 127.0.0.1 \
    ${SERVICE_TAG:+--service "$SERVICE_TAG"} \
    > "$LOG_DIR/flask_service.log" 2>&1 &
FLASK_PID=$!
echo "$FLASK_PID" > "$PID_DIR/flask.pid"
log "Flask agent service PID: $FLASK_PID"

# --- Wait for flask service ---
sleep 2
if ! kill -0 "$FLASK_PID" 2>/dev/null; then
    err "Flask service failed to start. Check $LOG_DIR/flask_service.log"
    exit 1
fi

# --- Start queue server ---
log "Starting queue server on port $QUEUE_PORT..."
QUEUE_SERVER_URL="http://127.0.0.1:$QUEUE_PORT" \
"$PYTHON" service_demos/queue/queue_server.py \
    --config config.json \
    ${SERVICE_TAG:+--service "$SERVICE_TAG"} \
    --port "$QUEUE_PORT" \
    > "$LOG_DIR/queue_server.log" 2>&1 &
QUEUE_PID=$!
echo "$QUEUE_PID" > "$PID_DIR/queue.pid"
log "Queue server PID: $QUEUE_PID"

# --- Wait for queue server ---
sleep 2
if ! kill -0 "$QUEUE_PID" 2>/dev/null; then
    err "Queue server failed to start. Check $LOG_DIR/queue_server.log"
    exit 1
fi

# --- Start dispatcher (optional) ---
if [[ "$START_DISPATCHER" == true ]]; then
    log "Starting dispatcher..."
    QUEUE_SERVER_URL="http://127.0.0.1:$QUEUE_PORT" \
    AGENT_SERVICE_URL="http://127.0.0.1:$FLASK_PORT" \
    "$PYTHON" service_demos/queue/dispatcher.py \
        > "$LOG_DIR/dispatcher.log" 2>&1 &
    DISPATCHER_PID=$!
    echo "$DISPATCHER_PID" > "$PID_DIR/dispatcher.pid"
    log "Dispatcher PID: $DISPATCHER_PID"
fi

# --- Summary ---
echo
log "Queue stack started successfully!"
echo "  Dashboard:     http://127.0.0.1:$QUEUE_PORT/"
echo "  Run history:   http://127.0.0.1:$QUEUE_PORT/runs"
echo "  Agents:        http://127.0.0.1:$QUEUE_PORT/agents"
echo "  Flask service: http://127.0.0.1:$FLASK_PORT/"
echo
log "Logs: $LOG_DIR/{flask_service,queue_server,dispatcher}.log"
log "PIDs: $PID_DIR/{flask,queue,dispatcher}.pid"
echo
warn "Press Ctrl+C to stop the stack"
echo

# --- Wait for any process to exit ---
wait -n 2>/dev/null || true
