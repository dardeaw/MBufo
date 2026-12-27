#!/bin/bash
# STRATA MODE — stop game/comfyui/other strata services, bring up the selected
# strata model service (:8081), waiting until the model is actually loaded.
# Usage: strata-on.sh [model-id]
#   qwen4-35b-mxfp4    (default) strata-qwen4-35b.service   prod v0.8.0, exp-adapt-v2
#   jamesrogers-mxfp4            strata-jamesrogers.service Qwen3.8 Flash Next MXFP4
#   tsaipifong-mxfp4             strata-mxfp4.service       (requires pack; panel gates availability)
#   nemochonk-nano-95b           strata-nemochonk.service   NemoChonk-Nano-95B-A7B (Mistral 5) Ultra pack
MODEL="${1:-qwen4-35b-mxfp4}"
LOG=/tmp/gpu-mode.log
log() { echo "$(date '+%F %T') [strata] $*" >> "$LOG"; }
export XDG_RUNTIME_DIR="/run/user/$(id -u)"
export DBUS_SESSION_BUS_ADDRESS="unix:path=/run/user/$(id -u)/bus"

ALL_SVC="strata-qwen4-35b.service strata-jamesrogers.service strata-mxfp4.service strata-nemochonk.service"
case "$MODEL" in
	qwen4-35b-mxfp4)   SVC=strata-qwen4-35b.service ;;
	jamesrogers-mxfp4) SVC=strata-jamesrogers.service ;;
	tsaipifong-mxfp4)  SVC=strata-mxfp4.service ;;
	nemochonk-nano-95b) SVC=strata-nemochonk.service ;;
	*) log "ERROR: unknown model '$MODEL'"; exit 2 ;;
esac

log "stopping game + comfyui + all strata services (target model: $MODEL -> $SVC)"
systemctl --user stop sunshine 2>/dev/null
systemctl --user stop gamescope-session-plus@steam 2>/dev/null
systemctl --user reset-failed sunshine comfyui.service comfyui-gallery.service strata-jamesrogers.service $ALL_SVC 2>/dev/null
systemctl --user stop comfyui.service comfyui-gallery.service 2>/dev/null
systemctl --user stop $ALL_SVC 2>/dev/null
# EJECT old model: kill any leftover serve.server and its strata binary child
# (service stop normally takes the whole cgroup; this is the belt-and-braces pass
# so VRAM/RAM from the old model is fully released before the new one loads).
pkill -f 'serve[.]server' 2>/dev/null
pkill -f 'serve/server[.]py' 2>/dev/null
pkill -f 'strata-v0[.]8[.]0' 2>/dev/null
pkill -f 'build-hip/strata' 2>/dev/null
pkill -f 'engine/strata' 2>/dev/null
pkill -f 'strata-nemochonk' 2>/dev/null
pkill -f 'ncx-mtpmux' 2>/dev/null
# wait until the old model processes are fully gone (eject confirmed)
for i in $(seq 1 60); do
	pgrep -f 'serve[.]server' >/dev/null && { sleep 1; continue; }
	pgrep -f 'strata-v0[.]8[.]0' >/dev/null && { sleep 1; continue; }
	pgrep -f 'build-hip/strata' >/dev/null && { sleep 1; continue; }
	pgrep -f 'engine/strata' >/dev/null && { sleep 1; continue; }
	pgrep -f 'strata-nemochonk' >/dev/null && { sleep 1; continue; }
	pgrep -f 'ncx-mtpmux' >/dev/null && { sleep 1; continue; }
	break
done
if pgrep -f 'serve[.]server|strata-v0[.]8[.]0|build-hip/strata|engine/strata|strata-nemochonk|ncx-mtpmux' >/dev/null; then
	log "WARN: old strata processes still alive after 60s eject wait, continuing anyway"
else
	log "eject complete: old model processes gone, VRAM/RAM released"
fi
sleep 2

log "starting $SVC (:8081, model $MODEL)"
systemctl --user reset-failed "$SVC" 2>/dev/null
systemctl --user restart "$SVC" 2>/dev/null

log "waiting for model load (health loaded:true, up to ~27min)"
for i in $(seq 1 330); do
	sleep 5
	if ! systemctl --user is-active --quiet "$SVC"; then
		log "ERROR: $SVC is not active"
		journalctl --user -u "$SVC" -n 15 --no-pager >> "$LOG" 2>/dev/null
		exit 1
	fi
	H=$(curl -s -m 2 http://127.0.0.1:8081/health 2>/dev/null)
	if echo "$H" | grep -q '"loaded": true'; then
		log "model loaded: $H"
		log "done $SVC active (:8081, model $MODEL), ready"
		exit 0
	fi
done
log "ERROR: model not loaded after ~1650s"
exit 1
