#!/usr/bin/env python3
"""GPU Mode Panel — switch .67 between Game / ComfyUI / Strata (mutually exclusive)."""
import json, os, subprocess, threading, time, urllib.request
from http.server import HTTPServer, BaseHTTPRequestHandler, ThreadingHTTPServer

HOME = os.path.expanduser('~')
BIN = f'{HOME}/.local/bin'
MODELOG = '/tmp/gpu-mode.log'
LOCK = threading.Lock()
STATE = {'busy': False, 'job': None, 'started': None, 'model': None}

# strata models selectable from the panel UI. 'checks' = files that must exist
# for the model to be usable; unavailable models are shown disabled in the UI.
MODELS = [
    {
        'id': 'qwen4-35b-mxfp4',
        'label': 'Qwen4-35B-A3B MXFP4',
        'sub': 'prod v0.8.0 / MTP+Vision / 262k',
        'service': 'strata-qwen4-35b.service',
        'model_name': 'qwen4-35b-a3b-mxfp4',
        'checks': [
            f'{HOME}/strata-prod-bin/strata-v0.8.0',
            f'{HOME}/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-MXFP4_MOE.gguf',
            f'{HOME}/models/Qwen4-35B-A3B-GGUF/mmproj-BF16.gguf',
            f'{HOME}/Strata-data/packs/qwen4-35b-mxfp4/dense.bin',
            f'{HOME}/strata-prod-config/exp-adapt-v2.json',
        ],
    },
    {
        'id': 'jamesrogers-mxfp4',
        'label': 'Qwen3.8 Flash Next MXFP4 (jamesrogers)',
        'sub': 'MXFP4 ngramQ8-NextN / no-MTP',
        'service': 'strata-jamesrogers.service',
        'model_name': 'qwen3.8-flash-next-tsaipifong-mxfp4-mtp',
        'checks': [
            f'{HOME}/strata-0210/build-hip/strata',
            f'{HOME}/Strata-data/models/jamesrogers-mxfp4/Qwen3.8-Flash-Next-MXFP4-ngramQ8-NextN.gguf',
            f'{HOME}/Strata-data/packs/jamesrogers-mxfp4/dense.bin',
            f'{HOME}/strata-0210/strata-jamesrogers-mxfp4-nomtp.json',
        ],
    },
    {
        'id': 'nemochonk-nano-95b',
        'label': 'NemoChonk-Nano-95B-A7B (Mistral 5)',
        'sub': 'Ultra pack / 262k / DMTP5+Vision',
        'service': 'strata-nemochonk.service',
        'model_name': 'nemochonk-nano-95b-a7b-preview',
        'checks': [
            f'{HOME}/nemochonk-work/bin/strata-nemochonk',
            f'{HOME}/nemochonk-work/models/packs/NemoChonk-Nano-95B-A7B-Ultra.strata',
            f'{HOME}/nemochonk-work/models/packs/NemoChonk-Nano-95B-A7B-DMTP5.strata',
            f'{HOME}/nemochonk-work/models/packs/NemoChonk-Nano-95B-A7B-Vision.strata',
            f'{HOME}/nemochonk-work/strata-mxfp4-rdna/terminal/serve/server.py',
            f'{HOME}/strata-prod-config/strata-nemochonk-ultra-panel.json',
        ],
    },
    {
        'id': 'tsaipifong-mxfp4',
        'label': 'Qwen3.8 Flash Next MXFP4 (tsaipifong)',
        'sub': 'MTP / ple-IQ4_NL',
        'service': 'strata-mxfp4.service',
        'model_name': 'qwen3.8-flash-next-tsaipifong-mxfp4-mtp',
        'checks': [
            f'{HOME}/strata-0210/engine/strata',
            f'{HOME}/Strata-data/models/tsaipifong-mxfp4/Swift-1.5-Qwen3.8-Flash-Next-MXFP4-ple-IQ4_NL-00001-of-00003.gguf',
            f'{HOME}/Strata-data/packs/tsaipifong-mxfp4/dense.bin',
            f'{HOME}/strata-0210/strata-tsaipifong-mxfp4-mtp.json',
        ],
    },
]

def running_model_name():
    try:
        req = urllib.request.Request('http://127.0.0.1:8081/health')
        with urllib.request.urlopen(req, timeout=2) as r:
            return json.loads(r.read().decode()).get('model', '') or ''
    except Exception:
        return ''

def models_status():
    run = running_model_name()
    out = []
    for m in MODELS:
        svc_active = sh(f"systemctl --user is-active {m['service']}") == 'active'
        out.append({
            'id': m['id'], 'label': m['label'], 'sub': m['sub'],
            'service': m['service'], 'model_name': m['model_name'],
            'available': all(os.path.exists(p) for p in m['checks']),
            'missing': [p for p in m['checks'] if not os.path.exists(p)],
            'service_active': svc_active,
            'active': bool(svc_active and (not run or run == m['model_name'])),
        })
    return out

def find_model(mid):
    for m in MODELS:
        if m['id'] == mid:
            return m
    return None

def sh(cmd, timeout=60):
    _c = '/sys/class/drm/card*-HDMI-A-4/enabled'
    if _c in cmd:
        import glob as _g
        _p = _g.glob(_c)
        cmd = cmd.replace(_c, _p[0] if _p else '/dev/null')
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout + r.stderr).strip()
    except subprocess.TimeoutExpired:
        return '(timeout)'

def http_ok(url):
    try:
        req = urllib.request.Request(url, headers={'Authorization': 'Bearer strata67'})
        urllib.request.urlopen(req, timeout=2)
        return True
    except Exception:
        return False

def pgrep(pat):
    for e in os.popen("ps -eo pid,args").read().splitlines():
        parts = e.split(None, 1)
        if len(parts) == 2 and pat in parts[1] and 'gpu-mode-panel' not in parts[1]:
            return True
    return False

def strata_running():
    return pgrep('serve.server') or pgrep('serve/server.py')

def steam_updating():
    """True while the Steam client is self-updating (streamed picture is black meanwhile)."""
    if pgrep('child-update-ui'):
        return True
    try:
        boot = f'{HOME}/.steam/steam/logs/bootstrap_log.txt'
        if time.time() - os.stat(boot).st_mtime < 180:
            with open(boot, errors='ignore') as f:
                tail = ''.join(f.readlines()[-5:])
            for kw in ('下載', '安裝', '更新', 'update'):
                if kw in tail:
                    return True
    except Exception:
        pass
    return False

def current_mode():
    if pgrep('gamescope -W '):
        return 'game'
    if strata_running():
        return 'strata'
    if sh('systemctl --user is-active comfyui.service') == 'active':
        return 'comfyui'
    return 'none'

def tail_log(n=14):
    try:
        with open(MODELOG) as f:
            return ''.join(f.readlines()[-n:])
    except Exception:
        return ''

def status():
    mode = current_mode()
    return {
        'mode': mode,
        'busy': STATE['busy'],
        'job': STATE['job'],
        'job_model': STATE.get('model'),
        'elapsed': round(time.time() - STATE['started']) if STATE['started'] and STATE['busy'] else 0,
        'gpu': gpu_info(),
        'details': {
            'game': {
                'session': sh('systemctl --user is-active gamescope-session-plus@steam'),
                'sunshine': sh('systemctl --user is-active sunshine'),
                'display': sh('cat /sys/class/drm/card*-HDMI-A-4/enabled 2>/dev/null | head -1'),
                'steam_updating': steam_updating(),
            },
            'comfyui': {
                'service': sh('systemctl --user is-active comfyui.service'),
                'web': http_ok('http://127.0.0.1:8188/system_stats'),
            },
            'strata': {
                'server': strata_running(),
                'model_loaded': http_ok('http://127.0.0.1:8081/v1/models'),
                'running_model': running_model_name(),
                'models': models_status(),
            },
        },
        'log_tail': tail_log(),
    }

def _read_first(pattern):
    import glob as _g
    for p in sorted(_g.glob(pattern)):
        try:
            return int(open(p).read().strip())
        except Exception:
            continue
    return 0


def gpu_info():
    busy = _read_first('/sys/class/drm/card*/device/gpu_busy_percent')
    used_mb = _read_first('/sys/class/drm/card*/device/mem_info_vram_used') // 1048576
    total_mb = _read_first('/sys/class/drm/card*/device/mem_info_vram_total') // 1048576
    def fmt(mb):
        return f'{mb/1024:.1f}' if mb >= 1024 else str(mb)
    return {'busy': busy, 'vram_used': fmt(used_mb), 'vram_total': fmt(total_mb)}

def do_switch(mode, model=None):
    if mode == 'strata':
        model = model or 'qwen4-35b-mxfp4'
        m = find_model(model)
        if m is None:
            return False, f'unknown model: {model}'
        missing = [p for p in m['checks'] if not os.path.exists(p)]
        if missing:
            return False, f"model unavailable ({model}): missing {', '.join(os.path.basename(p) for p in missing)}"
    script = {'game': 'game-on.sh', 'comfyui': 'comfyui-on.sh', 'strata': 'strata-on.sh'}[mode]
    with LOCK:
        if STATE['busy']:
            return False, 'another switch is running'
        STATE['busy'] = True
        STATE['job'] = mode
        STATE['model'] = model if mode == 'strata' else None
        STATE['started'] = time.time()
    def run():
        try:
            _args = ['bash', f'{BIN}/{script}'] + ([model] if mode == 'strata' and model else [])
            subprocess.run(_args, capture_output=True, text=True, timeout=1800)
        finally:
            with LOCK:
                STATE['busy'] = False
                STATE['job'] = None
    threading.Thread(target=run, daemon=True).start()
    return True, 'switching'

PAGE = r'''<!doctype html><html lang="zh-Hant"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NOBARA-PC · GPU 指揮中心</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;900&family=Noto+Sans+TC:wght@400;500;700;900&display=swap" rel="stylesheet">
<style>
:root{--bg:#05070d;--fg:#eef2ff;--mut:#8b95b8;--ac:#5be08a}
*{box-sizing:border-box;margin:0;padding:0}
html,body{min-height:100%}
body{background:var(--bg);color:var(--fg);font-family:"Noto Sans TC",system-ui,sans-serif;overflow-x:hidden;position:relative}
/* ambient background */
.bg{position:fixed;inset:0;z-index:-2;background:
 radial-gradient(1200px 700px at 15% -10%,rgba(56,120,255,.16),transparent 60%),
 radial-gradient(1000px 600px at 90% 10%,rgba(168,85,247,.14),transparent 60%),
 radial-gradient(900px 700px at 50% 110%,rgba(16,185,129,.12),transparent 60%),var(--bg)}
.grid{position:fixed;inset:0;z-index:-1;background-image:
 linear-gradient(rgba(120,150,255,.05) 1px,transparent 1px),
 linear-gradient(90deg,rgba(120,150,255,.05) 1px,transparent 1px);
 background-size:44px 44px;mask-image:radial-gradient(ellipse at 50% 30%,#000 30%,transparent 75%)}
.orb{position:fixed;border-radius:50%;filter:blur(90px);opacity:.5;z-index:-1;animation:float 14s ease-in-out infinite}
.orb.a{width:420px;height:420px;left:-120px;top:-80px;background:#2749c9}
.orb.b{width:380px;height:380px;right:-100px;top:20%;background:#7c3aed;animation-delay:-5s}
.orb.c{width:460px;height:460px;left:30%;bottom:-220px;background:#0e9f6e;animation-delay:-9s}
@keyframes float{0%,100%{transform:translateY(0) scale(1)}50%{transform:translateY(-40px) scale(1.08)}}

.wrap{max-width:1180px;margin:0 auto;padding:44px 22px 60px}
header{display:flex;justify-content:space-between;align-items:flex-end;flex-wrap:wrap;gap:18px;margin-bottom:36px}
.brand{display:flex;align-items:center;gap:16px}
.logo{width:58px;height:58px;border-radius:18px;display:grid;place-items:center;font-size:28px;
 background:linear-gradient(135deg,#3878ff,#a855f7 55%,#10b981);box-shadow:0 0 34px rgba(120,120,255,.45);animation:pulse 3s ease-in-out infinite}
@keyframes pulse{0%,100%{box-shadow:0 0 24px rgba(120,120,255,.35)}50%{box-shadow:0 0 46px rgba(160,120,255,.65)}}
h1{font-family:Orbitron,"Noto Sans TC",sans-serif;font-size:clamp(22px,3.4vw,34px);font-weight:900;letter-spacing:2px;
 background:linear-gradient(90deg,#9db6ff,#e879f9,#6ee7b7);-webkit-background-clip:text;background-clip:text;color:transparent}
.sub{color:var(--mut);font-size:13.5px;margin-top:5px;letter-spacing:.5px}
.chips{display:flex;gap:10px;flex-wrap:wrap;flex:none}
.chip{display:flex;align-items:center;gap:9px;padding:10px 16px;white-space:nowrap;flex:none;border-radius:14px;font-size:12.5px;
 background:rgba(20,26,44,.6);border:1px solid rgba(130,150,255,.16);backdrop-filter:blur(12px)}
.chip b{font-family:Orbitron,sans-serif;font-size:15px;color:#cfe0ff;white-space:nowrap;flex:none}
.dot{width:8px;height:8px;border-radius:50%;background:#5be08a;box-shadow:0 0 10px #5be08a;animation:blink 1.6s infinite}
@keyframes blink{50%{opacity:.35}}
.bar{height:6px;width:88px;border-radius:99px;background:#1b2236;overflow:hidden}
.bar i{display:block;height:100%;border-radius:99px;background:linear-gradient(90deg,#38f9d7,#3878ff);transition:width .6s}

/* cards */
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:22px}
.card{position:relative;border-radius:24px;padding:2px;cursor:pointer;user-select:none;overflow:hidden;
 background:linear-gradient(160deg,rgba(130,150,255,.22),rgba(130,150,255,.05) 40%,transparent);
 transition:transform .25s,filter .25s}
.card:hover{transform:translateY(-6px) scale(1.015)}
.card .in{border-radius:22px;padding:26px;height:100%;position:relative;overflow:hidden;
 background:linear-gradient(165deg,rgba(16,21,38,.92),rgba(10,13,24,.96));backdrop-filter:blur(14px)}
.card::after{content:"";position:absolute;inset:-52%;background:conic-gradient(from 0deg,transparent 0 78%,var(--ac) 88%,transparent 96%);
 animation:spin 5s linear infinite;opacity:0;transition:opacity .4s;z-index:-1}
.card:hover::after,.card.active::after{opacity:.55}
@keyframes spin{to{transform:rotate(1turn)}}
.card.active .in{background:linear-gradient(165deg,rgba(24,32,58,.95),rgba(10,13,24,.97))}
.glow{position:absolute;width:220px;height:220px;border-radius:50%;filter:blur(70px);background:var(--ac);opacity:.13;top:-60px;right:-50px;transition:opacity .4s}
.card:hover .glow,.card.active .glow{opacity:.3}
.badge{position:absolute;top:20px;right:20px;font-size:11px;font-weight:900;letter-spacing:2px;padding:5px 13px;border-radius:99px;
 color:#05070d;background:var(--ac);box-shadow:0 0 18px var(--ac);display:none;animation:blink 1.8s infinite}
.card.active .badge{display:block}
.badge.upd{background:#ffb86b;box-shadow:0 0 18px #ffb86b}
.icon{width:74px;height:74px;border-radius:22px;display:grid;place-items:center;font-size:36px;margin-bottom:18px;
 background:rgba(255,255,255,.05);border:1px solid rgba(255,255,255,.09);box-shadow:inset 0 0 26px rgba(255,255,255,.04);transition:transform .3s}
.card:hover .icon{transform:scale(1.12) rotate(-4deg)}
.name{font-size:21px;font-weight:900;margin-bottom:8px}
.name small{font-family:Orbitron,sans-serif;font-size:10.5px;color:var(--mut);letter-spacing:3px;margin-left:8px}
.desc{color:var(--mut);font-size:13px;line-height:1.75;min-height:66px}
.st{display:flex;flex-wrap:wrap;gap:7px;margin:16px 0 18px}
.pill{padding:4px 11px;border-radius:99px;font-size:11.5px;background:rgba(255,255,255,.05);color:var(--mut);border:1px solid rgba(255,255,255,.07)}
.pill.ok{color:#6ff0a4;border-color:rgba(111,240,164,.35);background:rgba(16,185,129,.1)}
.pill.ok::before{content:"● ";font-size:9px}
.pill.bad::before{content:"○ ";font-size:9px}
.mlab{font-size:10px;letter-spacing:3px;color:var(--mut);margin:2px 0 6px;font-weight:900}
.msel{width:100%;padding:10px 12px;border-radius:12px;background:rgba(255,255,255,.05);border:1px solid rgba(157,182,255,.3);color:var(--fg);font-family:inherit;font-size:13px;font-weight:700;margin:0 0 4px;cursor:pointer}
.msel option{background:#0d1324;color:var(--fg)}
.msel:disabled{opacity:.5;cursor:wait}
.btn{width:100%;padding:13px;border:none;border-radius:14px;font-family:inherit;font-size:14.5px;font-weight:900;letter-spacing:2px;cursor:pointer;
 color:#05070d;background:linear-gradient(90deg,var(--ac),color-mix(in srgb,var(--ac) 55%,#fff));
 box-shadow:0 8px 26px -10px var(--ac);transition:.2s}
.btn:hover{filter:brightness(1.15);box-shadow:0 12px 34px -8px var(--ac)}
.card.active .btn{background:rgba(255,255,255,.06);color:var(--mut);box-shadow:none;cursor:default}
.card.busy{pointer-events:none}
.card .load{position:absolute;inset:0;border-radius:22px;background:rgba(5,7,13,.72);backdrop-filter:blur(3px);
 display:none;place-items:center;flex-direction:column;gap:14px;font-size:13px;color:#cfe0ff;z-index:2}
.card.busy .load{display:grid}
/* realistic orbit loader */
.orbit{position:relative;width:74px;height:74px;filter:drop-shadow(0 0 10px var(--ac))}
.orbit svg{position:absolute;inset:0;width:100%;height:100%}
.orbit .track{fill:none;stroke:rgba(160,180,255,.14);stroke-width:3}
.orbit .arc{fill:none;stroke:url(#orbGrad);stroke-width:4;stroke-linecap:round;
 stroke-dasharray:150 100;transform-origin:50% 50%;animation:orbitSpin 1.15s cubic-bezier(.65,.05,.36,.95) infinite}
.orbit .halo{fill:none;stroke:var(--ac);stroke-width:10;opacity:.16;filter:blur(4px)}
.orbit .core{fill:var(--ac);opacity:.9;transform-origin:50% 50%;animation:orbitCore 1.15s ease-in-out infinite}
.orbit .sat{fill:#fff;opacity:.95;transform-origin:50% 50%;animation:orbitSat 2.3s linear infinite}
@keyframes orbitSpin{to{transform:rotate(1turn)}}
@keyframes orbitCore{0%,100%{transform:scale(.72);opacity:.55}50%{transform:scale(1);opacity:.95}}
@keyframes orbitSat{from{transform:rotate(0deg) translateX(30px)}to{transform:rotate(-360deg) translateX(30px)}}

/* console */
.panel{margin-top:26px;border-radius:20px;border:1px solid rgba(130,150,255,.14);background:rgba(10,14,26,.75);backdrop-filter:blur(14px);overflow:hidden}
.panel h3{font-family:Orbitron,sans-serif;font-size:11px;letter-spacing:3px;color:var(--mut);padding:14px 20px;border-bottom:1px solid rgba(130,150,255,.1);display:flex;align-items:center;gap:8px}
#log{padding:14px 20px;font:11.5px/1.9 ui-monospace,Consolas,monospace;color:#7f8ab0;white-space:pre-wrap;max-height:210px;overflow:auto}
#log b{color:#9db6ff;font-weight:500}
.toast{position:fixed;left:50%;bottom:34px;transform:translateX(-50%) translateY(80px);opacity:0;transition:.4s;z-index:9;
 padding:13px 26px;border-radius:14px;background:rgba(16,22,40,.92);border:1px solid rgba(130,150,255,.3);font-size:13.5px;backdrop-filter:blur(12px);box-shadow:0 14px 40px rgba(0,0,0,.5)}
.toast.show{transform:translateX(-50%) translateY(0);opacity:1}
.foot{text-align:center;color:#3d4763;font-size:11px;margin-top:34px;letter-spacing:2px;font-family:Orbitron,sans-serif}
@media(max-width:720px){.cards{grid-template-columns:1fr}.wrap{padding:26px 14px 40px}}
</style></head><body>
<div class="bg"></div><div class="grid"></div>
<div class="orb a"></div><div class="orb b"></div><div class="orb c"></div>

<div class="wrap">
<header>
 <div class="brand">
  <div class="logo">⚡</div>
  <div><h1>GPU 指揮中心</h1><div class="sub">NOBARA-PC · 192.168.68.67 · RX 9070 · 遊戲 / LLM / 生圖 三模式互斥調度</div></div>
 </div>
 <div class="chips">
  <div class="chip"><span class="dot"></span>PANEL ONLINE</div>
  <div class="chip">GPU <b id="gpubusy">--%</b><div class="bar"><i id="gpubar" style="width:0%"></div></div>
  <div class="chip" style="min-width:168px;justify-content:center">VRAM <b id="gpuvram">-- / --G</b></div>
 </div>
</header>

<div class="cards">
 <div class="card" data-m="game" style="--ac:#5be08a">
  <div class="in"><div class="glow"></div><div class="badge" id="game-badge">RUNNING</div>
   <div class="icon">🎮</div>
   <div class="name">遊戲模式<small>GAME</small></div>
   <div class="desc">重建乾淨 Big Picture 畫面 + Sunshine 串流。啟動後用 <b>Moonlight</b> 連線即玩。</div>
   <div class="st" id="st-game"></div>
   <button class="btn" onclick="go('game')">切換遊戲模式</button>
   <div class="load"><div class="orbit"><svg viewBox="0 0 74 74"><defs><linearGradient id="og0" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#fff"/><stop offset=".55" stop-color="var(--ac)"/><stop offset="1" stop-color="transparent"/></linearGradient></defs><circle class="halo" cx="37" cy="37" r="26"/><circle class="track" cx="37" cy="37" r="26"/><circle class="arc" cx="37" cy="37" r="26" stroke="url(#og0)"/><circle class="core" cx="37" cy="37" r="7"/><circle class="sat" cx="37" cy="37" r="3"/></svg></div><span>重建畫面中…</span></div>
  </div></div>

 <div class="card" data-m="strata" style="--ac:#9db6ff">
  <div class="in"><div class="glow"></div><div class="badge">RUNNING</div>
   <div class="icon">🧠</div>
   <div class="name">strata LLM<small>LLM · :8081</small></div>
   <div class="desc">卸載遊戲畫面 → 啟動 strata 並<b>自動載入所選模型</b>（數分鐘）。先選模型，按「確定」才會 eject 舊模型並載入新的；切換時 :8081 會中斷重啟。</div>
   <div class="mlab">MODEL · 模型選擇</div>
   <select id="strata-model" class="msel" aria-label="strata 模型" onchange="userModel=this.value;updateStrataBtn()"></select>
   <div class="st" id="st-strata"></div>
   <button class="btn" id="strata-btn" onclick="goStrata()">確定 · 切換到所選模型</button>
   <div class="load"><div class="orbit"><svg viewBox="0 0 74 74"><defs><linearGradient id="og1" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#fff"/><stop offset=".55" stop-color="var(--ac)"/><stop offset="1" stop-color="transparent"/></linearGradient></defs><circle class="halo" cx="37" cy="37" r="26"/><circle class="track" cx="37" cy="37" r="26"/><circle class="arc" cx="37" cy="37" r="26" stroke="url(#og1)"/><circle class="core" cx="37" cy="37" r="7"/><circle class="sat" cx="37" cy="37" r="3"/></svg></div><span id="loadtxt">載入模型中…</span></div>
  </div></div>

 <div class="card" data-m="comfyui" style="--ac:#ffb86b">
  <div class="in"><div class="glow"></div><div class="badge">RUNNING</div>
   <div class="icon">🎨</div>
   <div class="name">ComfyUI<small>IMAGE · :8188</small></div>
   <div class="desc">卸載遊戲與 LLM → 啟動 <b>ComfyUI</b> 生圖 + 圖庫服務。</div>
   <div class="st" id="st-comfyui"></div>
   <button class="btn" onclick="go('comfyui')">切換生圖模式</button>
   <div class="load"><div class="orbit"><svg viewBox="0 0 74 74"><defs><linearGradient id="og2" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#fff"/><stop offset=".55" stop-color="var(--ac)"/><stop offset="1" stop-color="transparent"/></linearGradient></defs><circle class="halo" cx="37" cy="37" r="26"/><circle class="track" cx="37" cy="37" r="26"/><circle class="arc" cx="37" cy="37" r="26" stroke="url(#og2)"/><circle class="core" cx="37" cy="37" r="7"/><circle class="sat" cx="37" cy="37" r="3"/></svg></div><span>啟動服務中…</span></div>
  </div></div>
</div>

<div class="panel"><h3>▍SYSTEM LOG · /tmp/gpu-mode.log</h3><pre id="log">載入中…</pre></div>
<div class="foot">NOBARA-PC GPU MODE PANEL · 8899</div>
</div>
<div class="toast" id="toast"></div>

<script>
const NAMES={game:'遊戲模式',strata:'strata LLM 模式',comfyui:'ComfyUI 模式'};
function toast(t){const el=document.getElementById('toast');el.textContent=t;el.classList.add('show');setTimeout(()=>el.classList.remove('show'),3200)}
async function go(m){
 if(!confirm('切換到「'+NAMES[m]+'」？\n（會卸載目前佔用 GPU 的模式）'))return;
 const r=await (await fetch('/switch',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({mode:m})})).json();
 toast(r.ok?('⚡ 開始切換 → '+NAMES[m]):('⚠ '+r.msg));
 setTimeout(refresh,1200);
}
let modelSig='';let userModel='';let activeModelId='';
function updateStrataBtn(){
 const sb=document.getElementById('strata-btn');const sel=document.getElementById('strata-model');
 if(!sb||!sel)return;
 const id=sel.value;
 sb.textContent=!id?'切換 LLM 模式':(activeModelId&&id!==activeModelId?'確定切換：'+id:'確定 · 重新載入所選模型');
}
async function goStrata(){
 const sel=document.getElementById('strata-model');const id=sel?sel.value:'';
 const opt=(sel&&id)?sel.options[sel.selectedIndex]:null;
 const lab=opt?opt.textContent:id;
 const r=await (await fetch('/switch',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({mode:'strata',model:id})})).json();
 toast(r.ok?('⚡ 開始切換 → '+lab):('⚠ '+r.msg));
 setTimeout(refresh,1200);
}
function syncModels(models,activeId){
 activeModelId=activeId||'';
 const sig=(models||[]).map(m=>m.id+':'+m.available+':'+m.active).join('|');
 if(sig===modelSig){updateStrataBtn();return;}modelSig=sig;
 const sel=document.getElementById('strata-model');if(!sel)return;
 sel.innerHTML=(models||[]).map(m=>{
  const tag=m.active?' ● 執行中':(m.available?'':'（缺檔不可用）');
  return '<option value="'+m.id+'"'+(m.available?'':' disabled')+'>'+m.label+' · '+m.sub+tag+'</option>';
 }).join('');
 if(userModel&&![...sel.options].some(o=>o.value===userModel&&!o.disabled))userModel='';
 const cur=userModel||activeId||sel.value;
 const wanted=[...sel.options].find(o=>o.value===cur&&!o.disabled);
 sel.value=wanted?wanted.value:((models||[]).find(m=>m.available)||{}).id||'';
 updateStrataBtn();
}
function pill(t,ok){return '<span class="pill '+(ok?'ok':'bad')+'">'+t+'</span>'}
async function refresh(){
 let s;try{s=await (await fetch('/status')).json()}catch(e){return}
 document.getElementById('gpubusy').textContent=s.gpu.busy+'%';
 document.getElementById('gpubar').style.width=s.gpu.busy+'%';
 document.getElementById('gpuvram').textContent=s.gpu.vram_used+' / '+s.gpu.vram_total+'G';
 const d=s.details;
 document.getElementById('st-game').innerHTML=pill('BP Session',d.game.session==='active')+pill('顯示輸出',d.game.display==='enabled')+pill('Sunshine',d.game.sunshine==='active');
 {const gb=document.getElementById('game-badge');if(gb){gb.textContent=d.game.steam_updating?'STEAM UPDATING':'RUNNING';gb.classList.toggle('upd',!!d.game.steam_updating);}}
 syncModels(d.strata.models,(d.strata.models||[]).find(m=>m.active)?.id||'');
 const am=(d.strata.models||[]).find(m=>m.active);
 document.getElementById('st-strata').innerHTML=pill('strata Server',d.strata.server)+pill('模型已載入',d.strata.model_loaded)+pill(am?('目前：'+am.label):(d.strata.running_model?('目前：'+d.strata.running_model):'尚未載入'),!!am);
 const sb=document.getElementById('strata-btn');if(sb){if(s.busy){sb.textContent='切換中…';}else{updateStrataBtn();}}
 const sm=document.getElementById('strata-model');if(sm)sm.disabled=!!s.busy;
 document.getElementById('st-comfyui').innerHTML=pill('ComfyUI 服務',d.comfyui.service==='active')+pill(':8188 就緒',d.comfyui.web);
 document.querySelectorAll('.card').forEach(c=>{
  const m=c.dataset.m;
  c.classList.toggle('active',s.mode===m&&!s.busy);
  c.classList.toggle('busy',s.busy&&s.job===m);
 });
 if(s.busy){const lt=document.getElementById('loadtxt');if(lt)lt.textContent=(s.job==='strata'?'載入模型中'+(s.job_model?'（'+s.job_model+'）':'')+'（可能數分鐘）…':'處理中…')+' '+s.elapsed+'s';}
 const lg=document.getElementById('log');
 lg.innerHTML=(s.log_tail||'').split('\n').map(l=>l.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/(prep|game|strata|comfyui)\]/,'<b>[$1]</b>')).join('\n')||'(尚無紀錄)';
 lg.scrollTop=lg.scrollHeight;
}
refresh();setInterval(refresh,3000);
</script></body></html>'''

class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype='application/json'):
        data = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header('Content-Type', ctype + '; charset=utf-8')
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == '/':
            self._send(200, PAGE, 'text/html')
        elif self.path == '/status':
            self._send(200, json.dumps(status()))
        else:
            self._send(404, '{}')

    def do_POST(self):
        if self.path == '/switch':
            try:
                n = int(self.headers.get('Content-Length', 0))
                _body = json.loads(self.rfile.read(n))
                mode = _body.get('mode', '')
                model = _body.get('model', '') or None
            except Exception:
                mode = ''
                model = None
            if mode not in ('game', 'comfyui', 'strata'):
                self._send(400, '{"error":"bad mode"}')
                return
            ok, msg = do_switch(mode, model)
            self._send(200 if ok else 409, json.dumps({'ok': ok, 'msg': msg}))
        else:
            self._send(404, '{}')

    def log_message(self, *a):
        pass

if __name__ == '__main__':
    ThreadingHTTPServer(('0.0.0.0', 8899), H).serve_forever()
