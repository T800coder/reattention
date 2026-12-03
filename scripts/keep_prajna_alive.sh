#!/bin/bash
# Lightweight keepalive daemon for the prajna SSH ControlMaster socket.
# Sends periodic BatchMode traffic so idle timeouts do not drop the multiplexed socket.
# Never attempts interactive authentication.

set -u

LOG="/Users/ishitvayadav/.ssh/keep_prajna_alive.log"
mkdir -p "$(dirname "$LOG")"

last_state=""
ok_count=0

log_line() {
    printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$1" >> "$LOG"
}

while true; do
    if ssh -O check prajna >/dev/null 2>&1; then
        if ssh -o BatchMode=yes -o ConnectTimeout=15 prajna true >/dev/null 2>&1; then
            ok_count=$((ok_count + 1))
            if [ "$last_state" != "ok" ] || [ $((ok_count % 5)) -eq 0 ]; then
                log_line "ok (beat=$ok_count)"
            fi
            last_state="ok"
        else
            if [ "$last_state" != "ping_failed" ]; then
                log_line "ping failed"
            fi
            last_state="ping_failed"
            ok_count=0
        fi
        sleep 120
    else
        if [ "$last_state" != "socket_down" ]; then
            log_line "socket down"
        fi
        last_state="socket_down"
        ok_count=0
        sleep 60
    fi
done
