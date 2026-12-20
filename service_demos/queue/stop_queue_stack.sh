#!/usr/bin/env bash
# stop_queue_stack.sh — Stop the queue stack started by start_queue_stack.sh

set -e

# Kill all related processes
pkill -f "queue_server.py" 2>/dev/null || true
pkill -f "flask_web_service.py" 2>/dev/null || true
pkill -f "dispatcher.py" 2>/dev/null || true

# Wait a moment for processes to clean up
sleep 2

# Check if anything is still running
REMAINING=$(ps aux | grep -E "queue_server|flask_web|dispatcher" | grep -v grep | wc -l)

if [ "$REMAINING" -gt 0 ]; then
    echo "[!] Warning: $REMAINING process(es) still running"
    ps aux | grep -E "queue_server|flask_web|dispatcher" | grep -v grep
    exit 1
else
    echo "[+] Queue stack stopped cleanly"
    exit 0
fi
