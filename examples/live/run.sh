#!/bin/bash
# Starts MediaMTX and app.py for the live viewer (log: live.log here). The machine's own settings come from local.env
# next to this file (not in git):
#   TRIGSBIN=<clip.trigsbin>  AUDIO=<soundtrack>  LIVE_HOST=<this PC's LAN address, given to browsers for WebRTC>
#   APP_ARGS="<more app.py options, e.g. --yaw 180 --centre 0.14 0.95 0.14 --radius 1.2>"
#   PYTHON=<python with torch, gsplat, av, websockets>  MEDIAMTX=<mediamtx binary>
# The GPU holds the clip only while someone watches (app.py --idle-unload).
cd "$(dirname "$0")"
source ./local.env
exec >> live.log 2>&1
echo "=== $(date '+%F %T') start"
pkill -f "mediamtx mediamtx.yml" ; pkill -f "python app.py"
MTX_WEBRTCADDITIONALHOSTS="$LIVE_HOST" "${MEDIAMTX:-mediamtx}" mediamtx.yml &
exec "${PYTHON:-python}" app.py "$TRIGSBIN" ${AUDIO:+--audio "$AUDIO"} $APP_ARGS
