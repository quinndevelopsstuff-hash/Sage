#!/usr/bin/env python3
"""
sage_web.py — Sage web chat interface with full dashboard.

A Flask + SocketIO server that exposes Sage as a browser-based chat.
Includes real-time streaming, todo sidebar, system stats, and password protection.

Requirements:
    pip install flask flask-socketio

Usage:
    python3 sage_web.py
    python3 sage_web.py --port 5000 --host 0.0.0.0
    python3 sage_web.py --password mysecretword

Then visit: http://<pi-ip>:5000
"""

import argparse
import datetime
import json
import os
import re
import sys
import threading
from pathlib import Path

# Add sage.py directory to path so we can import its functions
SAGE_DIR_PATH = Path(__file__).parent
sys.path.insert(0, str(SAGE_DIR_PATH))

from flask import Flask, render_template_string, request, session, redirect, url_for, jsonify
from flask_socketio import SocketIO, emit

# ---------------------------------------------------------------------------
# Import Sage internals
# ---------------------------------------------------------------------------
try:
    import importlib.util
    spec = importlib.util.spec_from_file_location("sage", SAGE_DIR_PATH / "sage.py")
    sage_module = importlib.util.load_from_spec(spec) if hasattr(importlib.util, 'load_from_spec') else None

    # Direct import approach
    import sage as sage_mod
    from sage import (
        load_config, config_int, config_bool,
        pick_model, ollama_call, ollama_call,
        route_question, extract_wiki_terms, retrieve_wiki_context,
        query_wolfram, query_guardian, fetch_news, format_news,
        search_local_files, write_to_sage, trash_sage_file,
        add_todo, complete_todo, remove_todo, list_todos,
        add_recurring_todo, load_recurring, is_due_today,
        load_config, build_system_prompt, build_file_tree,
        get_system_status, build_user_message,
        _WRITE_TRIGGERS, _SELF_KNOWLEDGE_TRIGGERS,
        _TODO_COMPLETE_TRIGGERS, _TODO_REMOVE_TRIGGERS,
        _RECURRING_TRIGGERS, _RECURRING_ADD,
        DEFAULT_MAIN_MODEL, DEFAULT_ROUTER_MODEL,
        SAGE_DIR, SAGE_CONFIG,
    )
    try:
        import psutil
        PSUTIL_OK = True
    except ImportError:
        PSUTIL_OK = False

    SAGE_AVAILABLE = True
except Exception as e:
    print(f"[warn] Could not import sage.py: {e}")
    print("[warn] Running in demo mode — responses will be simulated")
    SAGE_AVAILABLE = False
    DEFAULT_MAIN_MODEL   = "gemma2:2b"
    DEFAULT_ROUTER_MODEL = "gemma2:2b"
    PSUTIL_OK = False

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = Flask(__name__)
# Use a stable secret key so sessions survive server restarts
_KEY_FILE = Path.home() / "sage_ssl" / ".web_secret"
_KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
if not _KEY_FILE.exists():
    _KEY_FILE.write_bytes(os.urandom(32))
app.secret_key = _KEY_FILE.read_bytes()
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

# Global state
_config      = {}
_main_model  = DEFAULT_MAIN_MODEL if SAGE_AVAILABLE else "gemma2:2b"
_router_model= DEFAULT_ROUTER_MODEL if SAGE_AVAILABLE else "gemma2:2b"
_conversations: dict[str, list[dict]] = {}   # session_id -> messages
_system_prompt = ""
_wolfram_key   = ""
_guardian_key  = ""
_token_budget  = 600
_max_answer    = 1000
_password      = ""


def init_sage():
    global _config, _main_model, _router_model, _system_prompt
    global _wolfram_key, _guardian_key, _token_budget, _max_answer

    if not SAGE_AVAILABLE:
        return

    _config       = load_config()
    _wolfram_key  = _config.get("WOLFRAM_APP_ID", "")
    _guardian_key = _config.get("GUARDIAN_API_KEY", "")
    _token_budget = config_int(_config, "TOKEN_BUDGET", 600)
    _max_answer   = config_int(_config, "MAX_ANSWER_TOKENS", 1000)

    cfg_main      = _config.get("MAIN_MODEL",   "") or DEFAULT_MAIN_MODEL
    cfg_router    = _config.get("ROUTER_MODEL", "") or DEFAULT_ROUTER_MODEL
    _main_model   = cfg_main
    _router_model = cfg_router

    file_tree     = build_file_tree()
    username      = _config.get("USERNAME", "")
    location      = _config.get("LOCATION", "")
    timezone      = _config.get("TIMEZONE", "")
    _system_prompt = build_system_prompt(file_tree, username=username,
                                          location=location, timezone=timezone)


# ---------------------------------------------------------------------------
# Auth helpers
# ---------------------------------------------------------------------------

def login_required(f):
    from functools import wraps
    @wraps(f)
    def decorated(*args, **kwargs):
        if _password and not session.get("authenticated"):
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated


# ---------------------------------------------------------------------------
# Sage message processing
# ---------------------------------------------------------------------------

def process_message(sid: str, user_input: str):
    """
    Process a user message through Sage's routing pipeline.
    Streams tokens back to the client via SocketIO.
    """
    if sid not in _conversations:
        _conversations[sid] = [{"role": "system", "content": _system_prompt}]

    conversation = _conversations[sid]

    # ── Instant Python-handled commands ──────────────────────────────────────
    def emit_instant(text: str, source: str = ""):
        socketio.emit("token",    {"text": text, "done": False}, to=sid)
        socketio.emit("message_done", {"source": source}, to=sid)

    ui = user_input.strip()
    ui_lower = ui.lower()

    # Briefing — always Python-generated, never model
    if re.search(r"\b(daily\s+briefing|give\s+(me\s+)?(my\s+)?briefing|morning\s+briefing|briefing)\b",
                 ui, re.I):
        from sage import daily_briefing as _briefing
        emit_instant(_briefing(_wolfram_key), "system")
        return

    # Todo commands
    if re.search(r"\b(list|show|what are)\s+(my\s+)?(all\s+)?todos?\b", ui, re.I):
        emit_instant(list_todos(show_done="all" in ui_lower), "todos")
        return

    add_m = re.match(r"add\s+(?:a\s+)?todo[:\s]+(.+)", ui, re.I)
    if add_m:
        emit_instant(add_todo(add_m.group(1)), "todos")
        return

    if _TODO_COMPLETE_TRIGGERS.search(ui):
        emit_instant(complete_todo(ui), "todos")
        return

    if _TODO_REMOVE_TRIGGERS.search(ui):
        emit_instant(remove_todo(ui), "todos")
        return

    if _RECURRING_TRIGGERS.search(ui) and _RECURRING_ADD.search(ui):
        emit_instant(add_recurring_todo(ui), "recurring")
        return

    # ── Routing + context fetch ───────────────────────────────────────────────
    force_route = None
    if ui_lower.startswith("/file "):    force_route = "LOCAL";    ui = ui[6:].strip()
    elif ui_lower.startswith("/wiki "):  force_route = "WIKI";     ui = ui[6:].strip()
    elif ui_lower.startswith("/wolfram "):force_route = "WOLFRAM"; ui = ui[9:].strip()
    elif ui_lower.startswith("/guardian "):force_route = "GUARDIAN";ui = ui[10:].strip()
    elif ui_lower.startswith("/news"):   force_route = "NEWS";     ui = ui[5:].strip() or "latest news"
    elif ui_lower.startswith("/both "): force_route = "BOTH";     ui = ui[6:].strip()

    question = ui

    socketio.emit("status", {"text": "Thinking..."}, to=sid)

    gathered_contexts = []

    if SAGE_AVAILABLE:
        route = force_route or route_question(_router_model, question)
        word_budget = int(_token_budget / 1.3)

        if route == "WRITE":
            result = write_to_sage(_router_model, question)
            emit_instant(result, "write")
            return

        if route == "GUARDIAN":
            socketio.emit("status", {"text": "Searching The Guardian..."}, to=sid)
            g_ctx, g_note = query_guardian(question, _guardian_key, max_results=3)
            if g_ctx:
                gathered_contexts.append((g_note, g_ctx))

        if route in ("WIKI", "BOTH"):
            socketio.emit("status", {"text": "Searching Wikipedia..."}, to=sid)
            terms = extract_wiki_terms(_router_model, question)
            wiki_ctx, wiki_note = retrieve_wiki_context(
                _router_model, terms, question,
                word_budget // 2 if route == "BOTH" else word_budget
            )
            if wiki_ctx:
                gathered_contexts.append((wiki_note, wiki_ctx))

        if route == "WOLFRAM":
            socketio.emit("status", {"text": "Querying Wolfram Alpha..."}, to=sid)
            w_ctx, w_note = query_wolfram(question, _wolfram_key)
            if w_ctx:
                gathered_contexts.append((w_note, w_ctx))
            else:
                terms = extract_wiki_terms(_router_model, question)
                wiki_ctx, wiki_note = retrieve_wiki_context(
                    _router_model, terms, question, word_budget
                )
                if wiki_ctx:
                    gathered_contexts.append((wiki_note, wiki_ctx))

        if route in ("LOCAL", "BOTH"):
            socketio.emit("status", {"text": "Searching local files..."}, to=sid)
            l_ctx, l_note = search_local_files(
                question, word_budget // 2 if route == "BOTH" else word_budget,
                model=_router_model
            )
            if l_ctx:
                gathered_contexts.append((l_note, l_ctx))

        if route == "NEWS":
            socketio.emit("status", {"text": "Fetching headlines..."}, to=sid)
            headlines = fetch_news(max_per_feed=3)
            if headlines:
                gathered_contexts.append(("RSS News", format_news(headlines, max_items=8)))

    msg_content = build_user_message(question, gathered_contexts) if SAGE_AVAILABLE \
                  else f"Question: {question}"
    conversation.append({"role": "user", "content": msg_content})

    # ── Stream the answer ─────────────────────────────────────────────────────
    socketio.emit("status", {"text": "Generating answer..."}, to=sid)

    source_note = " | ".join(n for n, _ in gathered_contexts) if gathered_contexts else "model knowledge"

    import requests as req_lib
    payload = {
        "model": _main_model,
        "messages": conversation,
        "stream": True,
        "options": {"num_predict": _max_answer, "temperature": 0.7},
    }

    full_reply = []
    try:
        r = req_lib.post("http://localhost:11434/api/chat",
                         json=payload, stream=True, timeout=120)
        for line in r.iter_lines():
            if not line:
                continue
            chunk = json.loads(line)
            token = chunk.get("message", {}).get("content", "")
            if token:
                full_reply.append(token)
                socketio.emit("token", {"text": token, "done": False}, to=sid)
    except Exception as e:
        socketio.emit("token", {"text": f"\n[error] {e}", "done": False}, to=sid)

    reply = "".join(full_reply)
    conversation.append({"role": "assistant", "content": reply})

    # Trim history
    if len(conversation) > 9:
        conversation = [conversation[0]] + conversation[-8:]
    _conversations[sid] = conversation

    socketio.emit("message_done", {"source": source_note}, to=sid)


# ---------------------------------------------------------------------------
# API endpoints
# ---------------------------------------------------------------------------

@app.route("/api/debug")
def api_debug():
    """Debug endpoint — check what's working."""
    return jsonify({
        "sage_available": SAGE_AVAILABLE,
        "psutil_ok":      PSUTIL_OK,
        "main_model":     _main_model,
        "router_model":   _router_model,
        "wolfram":        bool(_wolfram_key),
        "guardian":       bool(_guardian_key),
        "session_auth":   session.get("authenticated", False),
    })


@app.route("/api/status")
def api_status():
    """System status for dashboard sidebar."""
    data = {"time": datetime.datetime.now().strftime("%I:%M %p")}
    if PSUTIL_OK:
        try:
            ram = psutil.virtual_memory()
            data["ram_pct"]  = round(ram.percent, 1)
            data["ram_used"] = ram.used  // (1024**2)
            data["ram_total"]= ram.total // (1024**2)
        except Exception: pass
        try:
            data["cpu_pct"] = psutil.cpu_percent(interval=0.3)
        except Exception: pass
        try:
            temps = psutil.sensors_temperatures()
            if temps:
                for entries in temps.values():
                    if entries:
                        data["temp"] = round(entries[0].current, 1)
                        break
        except Exception: pass
        try:
            uptime = datetime.datetime.now().timestamp() - psutil.boot_time()
            h, r = divmod(int(uptime), 3600)
            data["uptime"] = f"{h}h {r//60}m"
        except Exception: pass
    data["model"] = _main_model
    return jsonify(data)


@app.route("/api/todos")
def api_todos():
    if not SAGE_AVAILABLE:
        return jsonify({"pending": [], "done": [], "recurring": []})
    from sage import load_todos, load_recurring, is_due_today
    todos     = load_todos()
    recurring = load_recurring()
    return jsonify({
        "pending":   [{"id": i, "text": t} for i, d, t in todos if not d],
        "done":      [{"id": i, "text": t} for i, d, t in todos if d],
        "recurring": [{"text": r["text"], "label": r["day"].title() if r["freq"]=="weekly" else r["freq"].title(), "due": is_due_today(r)} for r in recurring],
    })


@app.route("/api/todo/add", methods=["POST"])
def api_todo_add():
    text = request.json.get("text", "").strip()
    if not text or not SAGE_AVAILABLE:
        return jsonify({"ok": False})
    add_todo(text)
    return jsonify({"ok": True})


@app.route("/api/todo/complete", methods=["POST"])
def api_todo_complete():
    text = request.json.get("text", "").strip()
    if not text or not SAGE_AVAILABLE:
        return jsonify({"ok": False})
    complete_todo(f"complete todo: {text}")
    return jsonify({"ok": True})


@app.route("/api/todo/remove", methods=["POST"])
def api_todo_remove():
    text = request.json.get("text", "").strip()
    if not text or not SAGE_AVAILABLE:
        return jsonify({"ok": False})
    remove_todo(f"remove todo: {text}")
    return jsonify({"ok": True})


# ---------------------------------------------------------------------------
# SocketIO events
# ---------------------------------------------------------------------------

@socketio.on("connect")
def on_connect():
    if _password and not session.get("authenticated"):
        return False  # reject unauthenticated WS connections

@socketio.on("message")
def on_message(data):
    sid  = request.sid
    text = data.get("text", "").strip()
    if not text:
        return
    thread = threading.Thread(target=process_message, args=(sid, text), daemon=True)
    thread.start()


# ---------------------------------------------------------------------------
# Login / main routes
# ---------------------------------------------------------------------------

LOGIN_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Sage — Login</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;800&display=swap');
*{margin:0;padding:0;box-sizing:border-box}
body{background:#050810;min-height:100vh;display:flex;align-items:center;justify-content:center;font-family:'Space Mono',monospace;}
body::before{content:'';position:fixed;inset:0;background-image:linear-gradient(rgba(255,255,255,0.025) 1px,transparent 1px),linear-gradient(90deg,rgba(255,255,255,0.025) 1px,transparent 1px);background-size:40px 40px;z-index:0;}
.card{position:relative;z-index:1;background:rgba(10,15,30,0.9);border:1px solid #1e293b;border-radius:16px;padding:48px;width:360px;text-align:center;backdrop-filter:blur(20px);}
h1{font-family:'Syne',sans-serif;font-weight:800;font-size:32px;color:#f1f5f9;letter-spacing:4px;margin-bottom:8px;}
p{color:#334155;font-size:11px;letter-spacing:2px;margin-bottom:32px;}
input{width:100%;background:rgba(255,255,255,0.04);border:1px solid #1e293b;border-radius:8px;padding:12px 16px;color:#e2e8f0;font-family:'Space Mono',monospace;font-size:13px;outline:none;transition:border 0.2s;}
input:focus{border-color:#334155;}
button{width:100%;margin-top:16px;background:rgba(99,102,241,0.15);border:1px solid rgba(99,102,241,0.3);border-radius:8px;padding:12px;color:#a5b4fc;font-family:'Space Mono',monospace;font-size:13px;cursor:pointer;letter-spacing:1px;transition:all 0.2s;}
button:hover{background:rgba(99,102,241,0.25);border-color:rgba(99,102,241,0.5);}
.error{color:#f87171;font-size:11px;margin-top:12px;}
</style>
</head>
<body>
<div class="card">
  <h1>SAGE</h1>
  <p>LOCAL AI ASSISTANT</p>
  <form method="POST">
    <input type="password" name="password" placeholder="enter password" autofocus>
    <button type="submit">ENTER</button>
    {% if error %}<div class="error">incorrect password</div>{% endif %}
  </form>
</div>
</body>
</html>"""


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="theme-color" content="#020408">
<title>Sage</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/socket.io/4.6.1/socket.io.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/marked/9.1.6/marked.min.js"></script>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=Syne:wght@700;800&display=swap" rel="stylesheet">
<style>
:root {
  --bg:      #020408;
  --bg2:     #080d18;
  --bg3:     #0d1525;
  --border:  #1a2540;
  --border2: #2a3a5a;
  --text:    #dde4f0;
  --dim:     #4a6080;
  --dim2:    #2a3a5a;
  --accent:  #7b9fff;
  --green:   #4dffb0;
  --red:     #ff6b8a;
  --orange:  #ffaa44;
}
* { margin:0; padding:0; box-sizing:border-box; }
html { height:100%; }
body {
  background-color:var(--bg);
  /* Grid baked into body — eliminates the position:fixed ::before pseudo-element.
     On iOS Safari, position:fixed pseudo-elements create a GPU compositing layer
     that intercepts touch events even with pointer-events:none. */
  background-image:
    linear-gradient(rgba(123,159,255,0.03) 1px, transparent 1px),
    linear-gradient(90deg, rgba(123,159,255,0.03) 1px, transparent 1px);
  background-size:32px 32px;
  color:var(--text);
  font-family:'IBM Plex Mono', monospace;
  display:flex;
  flex-direction:column;
  height:100dvh;
}

/* ── Header ── */
header {
  position:relative; z-index:10;
  background:rgba(2,4,8,0.95);
  border-bottom:1px solid var(--border);
  padding:0 16px;
  /* safe-area-inset-top handles iPhone notch / Dynamic Island */
  padding-top:env(safe-area-inset-top);
  height:calc(50px + env(safe-area-inset-top));
  display:flex; align-items:center; justify-content:space-between;
  flex-shrink:0;
  -webkit-backdrop-filter:blur(12px);
  backdrop-filter:blur(12px);
}
.logo {
  font-family:'Syne', sans-serif;
  font-weight:800;
  font-size:17px;
  letter-spacing:5px;
  color:#fff;
}
.hdr-right { display:flex; align-items:center; gap:10px; }
.hdr-pill {
  font-size:9px; letter-spacing:1px;
  background:var(--bg3); border:1px solid var(--border);
  border-radius:20px; padding:3px 10px; color:var(--dim);
}
#hdr-temp-dot { display:inline-block; width:6px; height:6px; border-radius:50%; background:var(--green); margin-right:4px; }

/* ── Layout ── */
.layout {
  display:flex; flex:1; overflow:hidden;
}

/* ── Sidebar ── */
.sidebar {
  width:260px;
  flex-shrink:0;
  background:var(--bg2);
  border-right:1px solid var(--border);
  display:flex; flex-direction:column;
  overflow:hidden;
  transition:transform 0.28s cubic-bezier(0.4,0,0.2,1), opacity 0.28s ease;
}
.sidebar.closed { width:0; opacity:0; pointer-events:none; overflow:hidden; }
.sidebar-scroll {
  overflow-y:auto;
  -webkit-overflow-scrolling:touch;
  flex:1;
  padding:16px;
  display:flex; flex-direction:column; gap:18px;
}
.sidebar-scroll::-webkit-scrollbar { width:3px; }
.sidebar-scroll::-webkit-scrollbar-thumb { background:var(--border2); border-radius:2px; }

.s-section { display:flex; flex-direction:column; gap:6px; }
.s-label { font-size:8px; letter-spacing:2px; color:var(--dim); text-transform:uppercase; padding-bottom:4px; border-bottom:1px solid var(--border); }

.stat-row { display:flex; justify-content:space-between; font-size:10px; padding:3px 0; }
.stat-key { color:var(--dim); }
.stat-val { color:var(--text); }
.stat-bar { height:2px; background:var(--border); border-radius:1px; margin-top:2px; }
.stat-bar-fill { height:100%; background:var(--accent); border-radius:1px; transition:width 0.5s; }

.todo-item { display:flex; align-items:flex-start; gap:8px; padding:5px 0; border-bottom:1px solid var(--border); font-size:10px; }
.todo-item:last-child { border-bottom:none; }
.todo-cb { width:13px; height:13px; border:1px solid var(--border2); border-radius:3px; flex-shrink:0; cursor:pointer; display:flex; align-items:center; justify-content:center; margin-top:1px; transition:all 0.15s; }
.todo-cb:hover { border-color:var(--green); }
.todo-cb.done { background:var(--green); border-color:var(--green); }
.todo-cb.done::after { content:'✓'; color:#000; font-size:8px; }
.todo-text { flex:1; line-height:1.4; color:var(--text); }
.todo-text.done { color:var(--dim); text-decoration:line-through; }
.todo-del { background:none; border:none; color:var(--dim); cursor:pointer; font-size:13px; padding:0 2px; line-height:1; }
.todo-del:hover { color:var(--red); }
.todo-add { display:flex; gap:6px; margin-top:6px; }
.todo-add input { flex:1; background:var(--bg3); border:1px solid var(--border); border-radius:6px; padding:5px 8px; color:var(--text); font-family:'IBM Plex Mono',monospace; font-size:10px; outline:none; }
.todo-add input:focus { border-color:var(--border2); }
.todo-add button { background:var(--bg3); border:1px solid var(--border); color:var(--accent); border-radius:6px; padding:5px 10px; cursor:pointer; font-size:12px; }

.rec-item { display:flex; align-items:center; gap:7px; padding:4px 0; border-bottom:1px solid var(--border); font-size:10px; }
.rec-item:last-child { border-bottom:none; }
.rec-badge { font-size:8px; padding:1px 7px; border-radius:10px; border:1px solid var(--border2); color:var(--dim); white-space:nowrap; }
.rec-due { color:var(--green); }

/* ── Chat ── */
.chat { flex:1; display:flex; flex-direction:column; overflow:hidden; min-width:0; }

.messages {
  flex:1; overflow-y:auto;
  -webkit-overflow-scrolling:touch;
  padding:16px;
  display:flex; flex-direction:column; gap:14px;
}
.messages::-webkit-scrollbar { width:3px; }
.messages::-webkit-scrollbar-thumb { background:var(--border2); border-radius:2px; }

.msg { display:flex; flex-direction:column; gap:3px; max-width:82%; animation:fadeUp 0.18s ease; }
@keyframes fadeUp { from{opacity:0;transform:translateY(6px)} to{opacity:1;transform:translateY(0)} }
.msg.user { align-self:flex-end; align-items:flex-end; }
.msg.sage { align-self:flex-start; align-items:flex-start; }
.msg-who { font-size:8px; letter-spacing:1.5px; color:var(--dim); text-transform:uppercase; }
.msg-bubble {
  padding:10px 13px; border-radius:10px;
  font-size:12px; line-height:1.65;
  word-break:break-word;
}
.msg.user .msg-bubble {
  background:rgba(123,159,255,0.1);
  border:1px solid rgba(123,159,255,0.2);
  border-bottom-right-radius:3px;
}
.msg.sage .msg-bubble {
  background:var(--bg3);
  border:1px solid var(--border);
  border-bottom-left-radius:3px;
}
/* streaming cursor */
.msg-bubble.streaming::after {
  content:'▋';
  color:var(--accent);
  animation:blink 0.7s step-end infinite;
  margin-left:1px;
}
@keyframes blink { 50%{opacity:0} }

.msg-meta { display:flex; align-items:center; gap:6px; flex-wrap:wrap; }
.msg-time { font-size:8px; color:var(--dim2); }
.src-badge {
  font-size:8px; padding:1px 7px; border-radius:10px; border:1px solid;
}
.badge-wiki     { color:#60a5fa; border-color:rgba(96,165,250,0.25); }
.badge-wolfram  { color:#fb923c; border-color:rgba(251,146,60,0.25); }
.badge-guardian { color:#4dffb0; border-color:rgba(77,255,176,0.25); }
.badge-arxiv    { color:#c084fc; border-color:rgba(192,132,252,0.25); }
.badge-local    { color:#fbbf24; border-color:rgba(251,191,36,0.25); }
.badge-rss      { color:#fb923c; border-color:rgba(251,146,60,0.25); }
.badge-model    { color:var(--dim); border-color:var(--border); }

/* thinking bubble */
.thinking {
  align-self:flex-start;
  background:var(--bg3); border:1px solid var(--border);
  border-radius:10px; border-bottom-left-radius:3px;
  padding:10px 14px;
  display:flex; flex-direction:column; gap:6px;
  animation:fadeUp 0.18s ease;
}
.thinking-txt { font-size:10px; color:var(--dim); min-height:14px; }
.thinking-dots { display:flex; gap:4px; }
.thinking-dot {
  width:5px; height:5px; border-radius:50%; background:var(--accent);
  animation:pulse 1.4s ease-in-out infinite;
}
.thinking-dot:nth-child(2){animation-delay:.2s}
.thinking-dot:nth-child(3){animation-delay:.4s}
@keyframes pulse{0%,80%,100%{opacity:.2;transform:scale(.8)}40%{opacity:1;transform:scale(1)}}

/* welcome */
.welcome { text-align:center; padding:40px 20px; color:var(--dim); margin:auto 0; }
.welcome h2 { font-family:'Syne',sans-serif; font-size:26px; letter-spacing:4px; color:#fff; margin-bottom:6px; }
.welcome p { font-size:10px; letter-spacing:1px; margin-bottom:24px; }
.hints { display:grid; grid-template-columns:1fr 1fr; gap:7px; max-width:380px; margin:0 auto; }
.hint { background:var(--bg3); border:1px solid var(--border); border-radius:8px; padding:8px 11px; font-size:9px; color:var(--dim); cursor:pointer; text-align:left; transition:all 0.15s; font-family:'IBM Plex Mono',monospace; }
.hint:hover, .hint:active { border-color:var(--border2); color:var(--text); }
@media(max-width:480px){ .hints{grid-template-columns:1fr} }

/* status bar */
#status-bar { font-size:9px; color:var(--dim); padding:3px 16px; border-top:1px solid var(--border); background:var(--bg2); min-height:20px; flex-shrink:0; }

/* input */
.input-bar {
  display:flex; gap:8px;
  padding:10px 14px;
  /* safe-area-inset-bottom keeps buttons above iPhone home indicator */
  padding-bottom:calc(10px + env(safe-area-inset-bottom));
  border-top:1px solid var(--border);
  background:var(--bg2); flex-shrink:0;
}
#msg-input {
  flex:1; background:var(--bg3); border:1px solid var(--border);
  border-radius:9px; padding:9px 13px; color:var(--text);
  font-family:'IBM Plex Mono',monospace; font-size:12px;
  outline:none; resize:none; max-height:100px; line-height:1.5;
}
#msg-input:focus { border-color:var(--border2); }
#msg-input::placeholder { color:var(--dim2); }
.action-btn {
  background:var(--bg3); border:1px solid var(--border);
  border-radius:9px; width:40px; height:40px;
  display:flex; align-items:center; justify-content:center;
  cursor:pointer; font-size:16px; flex-shrink:0;
  transition:all 0.15s; color:var(--dim);
  -webkit-tap-highlight-color:transparent;
  touch-action:manipulation;
}
.action-btn:hover, .action-btn:active { border-color:var(--border2); color:var(--text); }
#send-btn { color:var(--accent); border-color:rgba(123,159,255,0.3); background:rgba(123,159,255,0.08); }
#send-btn:active { background:rgba(123,159,255,0.2); }
#send-btn:disabled { opacity:0.4; cursor:default; }
#voice-btn.listening { color:var(--red); border-color:rgba(255,107,138,0.4); animation:voicePulse 1s ease-in-out infinite; }
#voice-btn.speaking  { color:var(--accent); border-color:rgba(123,159,255,0.4); }
@keyframes voicePulse{0%,100%{box-shadow:0 0 0 0 rgba(255,107,138,0.3)}50%{box-shadow:0 0 0 7px rgba(255,107,138,0)}}

/* header buttons */
#toggle-btn {
  background:none; border:1px solid var(--border); color:var(--dim);
  border-radius:6px; width:28px; height:28px; cursor:pointer;
  font-size:13px; display:flex; align-items:center; justify-content:center;
  -webkit-tap-highlight-color:transparent; touch-action:manipulation;
}
#tts-btn {
  font-size:9px; letter-spacing:1px; font-family:'IBM Plex Mono',monospace;
  background:none; border:1px solid var(--border); color:var(--dim);
  border-radius:6px; padding:4px 9px; cursor:pointer;
  -webkit-tap-highlight-color:transparent; touch-action:manipulation;
}
#tts-btn.on { color:var(--accent); border-color:rgba(123,159,255,0.4); }
</style>
</head>
<body>
<header>
  <div style="display:flex;align-items:center;gap:10px">
    <button id="toggle-btn" onclick="toggleSidebar()">☰</button>
    <span class="logo">SAGE</span>
  </div>
  <div class="hdr-right">
    <button id="tts-btn" onclick="toggleTTS()">TTS OFF</button>
    <div class="hdr-pill"><span id="hdr-temp-dot"></span><span id="hdr-temp">--°C</span></div>
    <div class="hdr-pill" id="hdr-ram-pill" style="display:none"><span id="hdr-ram">--%</span> RAM</div>
  </div>
</header>

<div class="layout">
  <aside class="sidebar closed" id="sidebar">
    <div class="sidebar-scroll">
      <div class="s-section">
        <div class="s-label">System</div>
        <div class="stat-row"><span class="stat-key">Time</span><span class="stat-val" id="s-time">--</span></div>
        <div class="stat-row"><span class="stat-key">Uptime</span><span class="stat-val" id="s-uptime">--</span></div>
        <div>
          <div class="stat-row"><span class="stat-key">RAM</span><span class="stat-val" id="s-ram">--</span></div>
          <div class="stat-bar"><div class="stat-bar-fill" id="s-ram-bar" style="width:0"></div></div>
        </div>
        <div>
          <div class="stat-row"><span class="stat-key">CPU</span><span class="stat-val" id="s-cpu">--</span></div>
          <div class="stat-bar"><div class="stat-bar-fill" id="s-cpu-bar" style="width:0"></div></div>
        </div>
        <div class="stat-row"><span class="stat-key">Temp</span><span class="stat-val" id="s-temp">--</span></div>
        <div class="stat-row"><span class="stat-key">Model</span><span class="stat-val" id="s-model" style="font-size:9px">--</span></div>
      </div>

      <div class="s-section">
        <div class="s-label">Todos</div>
        <div id="todo-list"><div style="font-size:10px;color:var(--dim2)">loading...</div></div>
        <div class="todo-add">
          <input id="todo-input" placeholder="add todo..." maxlength="120"
                 onkeydown="if(event.key==='Enter')addTodoFromInput()">
          <button onclick="addTodoFromInput()">+</button>
        </div>
      </div>

      <div class="s-section">
        <div class="s-label">Recurring</div>
        <div id="rec-list"><div style="font-size:10px;color:var(--dim2)">loading...</div></div>
      </div>
    </div>
  </aside>

  <div class="chat">
    <div class="messages" id="messages">
      <div class="welcome" id="welcome">
        <h2>SAGE</h2>
        <p>LOCAL AI — RASPBERRY PI 5</p>
        <div class="hints">
          <div class="hint" onclick="useHint(this)">What is the speed of light?</div>
          <div class="hint" onclick="useHint(this)">/wiki Dyatlov Pass incident</div>
          <div class="hint" onclick="useHint(this)">/wolfram 5V × 3A in watts</div>
          <div class="hint" onclick="useHint(this)">list my todos</div>
          <div class="hint" onclick="useHint(this)">/guardian climate change 2026</div>
          <div class="hint" onclick="useHint(this)">give me my daily briefing</div>
        </div>
      </div>
    </div>

    <div id="status-bar"></div>

    <div class="input-bar">
      <textarea id="msg-input" rows="1" placeholder="Ask Sage anything..."
                onkeydown="if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();sendMessage()}"></textarea>
      <button class="action-btn" id="voice-btn" onclick="toggleVoice()">🎤</button>
      <button class="action-btn" id="send-btn" onclick="sendMessage()">↑</button>
    </div>
  </div>
</div>

<script>
if (window.marked) marked.use({breaks:true, gfm:true});

/* Use var (not const/let) at global scope: if io() throws (CDN blocked,
   network error), const/let variables stay in the temporal dead zone and
   every onclick handler silently throws ReferenceError. var hoists as
   undefined so the page degrades gracefully instead of dying. */
var socket;
try { socket = io(); } catch(e) {
  socket = {on:function(){}, emit:function(){}, off:function(){}, connected:false};
}
var generating = false;
var currentBubble = null;
var streamBuf = '';
var ttsOn = false;
var listening = false;
var recognition = null;

// ── Socket ────────────────────────────────────────────────────────────────────
socket.on('token', function(d) {
  if (!currentBubble) return;
  // show sage bubble and remove thinking on first token
  var th = document.getElementById('thinking-bubble');
  if (th && currentBubble.closest('.msg').style.display === 'none') {
    th.remove();
    currentBubble.closest('.msg').style.display = '';
  }
  streamBuf += d.text;
  currentBubble.innerHTML = window.marked ? marked.parse(streamBuf) : streamBuf;
  scrollBottom();
});

socket.on('message_done', function(d) {
  generating = false;
  document.getElementById('send-btn').disabled = false;
  if (currentBubble) {
    currentBubble.classList.remove('streaming');
    // source badges
    if (d.source) {
      var meta = document.createElement('div');
      meta.className = 'msg-meta';
      var badgeMap = {wikipedia:'badge-wiki',wolfram:'badge-wolfram',guardian:'badge-guardian',arxiv:'badge-arxiv',local:'badge-local',rss:'badge-rss'};
      d.source.split('|').forEach(function(p) {
        p = p.trim();
        if (!p) return;
        var b = document.createElement('span');
        b.className = 'src-badge';
        var k = Object.keys(badgeMap).find(function(x){return p.toLowerCase().includes(x);});
        b.classList.add(k ? badgeMap[k] : 'badge-model');
        b.textContent = p.replace(/pass-[12] */gi,'').replace(/Wikipedia.*:/i,'Wikipedia').trim();
        meta.appendChild(b);
      });
      var ts = document.createElement('span');
      ts.className = 'msg-time';
      ts.textContent = new Date().toLocaleTimeString([],{hour:'2-digit',minute:'2-digit'});
      meta.appendChild(ts);
      currentBubble.closest('.msg').appendChild(meta);
    }
    // TTS
    if (ttsOn) speakText(currentBubble.textContent);
  }
  // remove thinking bubble
  var t = document.getElementById('thinking-bubble');
  if (t) t.remove();
  currentBubble = null;
  streamBuf = '';
  document.getElementById('status-bar').textContent = '';
  refreshTodos();
});

socket.on('status', function(d) {
  document.getElementById('status-bar').textContent = d.text || '';
  var t = document.getElementById('thinking-bubble');
  if (t) t.querySelector('.thinking-txt').textContent = d.text || '';
});

// ── Send ──────────────────────────────────────────────────────────────────────
function sendMessage() {
  var input = document.getElementById('msg-input');
  var text = input.value.trim();
  if (!text || generating) return;

  var w = document.getElementById('welcome');
  if (w) w.remove();

  appendMsg('user', text);

  // thinking bubble
  var msgs = document.getElementById('messages');
  var th = document.createElement('div');
  th.id = 'thinking-bubble';
  th.className = 'thinking';
  th.innerHTML = '<div class="thinking-txt">Thinking...</div><div class="thinking-dots"><div class="thinking-dot"></div><div class="thinking-dot"></div><div class="thinking-dot"></div></div>';
  msgs.appendChild(th);

  currentBubble = appendMsg('sage', '');
  currentBubble.classList.add('streaming');
  currentBubble.closest('.msg').style.display = 'none';

  generating = true;
  streamBuf = '';
  document.getElementById('send-btn').disabled = true;
  socket.emit('message', {text: text});
  input.value = '';
  input.style.height = 'auto';
  scrollBottom();
}



function appendMsg(role, text) {
  var msgs = document.getElementById('messages');
  var msg = document.createElement('div');
  msg.className = 'msg ' + role;
  var who = document.createElement('div');
  who.className = 'msg-who';
  who.textContent = role === 'user' ? 'You' : 'Sage';
  var bubble = document.createElement('div');
  bubble.className = 'msg-bubble';
  if (text) bubble.textContent = text;
  msg.appendChild(who);
  msg.appendChild(bubble);
  msgs.appendChild(msg);
  scrollBottom();
  return bubble;
}

function scrollBottom() {
  var m = document.getElementById('messages');
  m.scrollTop = m.scrollHeight;
}

function useHint(el) {
  document.getElementById('msg-input').value = el.textContent;
  sendMessage();
}

// ── Sidebar ───────────────────────────────────────────────────────────────────
var sidebarOpen = false;
function toggleSidebar() {
  sidebarOpen = !sidebarOpen;
  document.getElementById('sidebar').classList.toggle('closed', !sidebarOpen);
}

// ── System status ─────────────────────────────────────────────────────────────
function refreshStatus() {
  fetch('/api/status').then(function(r){ return r.json(); }).then(function(d) {
    if (d.time)    document.getElementById('s-time').textContent = d.time;
    if (d.uptime)  document.getElementById('s-uptime').textContent = d.uptime;
    if (d.model)   document.getElementById('s-model').textContent = d.model;
    if (d.temp != null) {
      var t = d.temp;
      document.getElementById('s-temp').textContent = t + '°C';
      document.getElementById('hdr-temp').textContent = t + '°C';
      document.getElementById('hdr-temp-dot').style.background = t > 75 ? '#ff6b8a' : t > 60 ? '#ffaa44' : '#4dffb0';
    }
    if (d.ram_pct != null) {
      document.getElementById('s-ram').textContent = d.ram_used + 'MB / ' + d.ram_total + 'MB';
      document.getElementById('s-ram-bar').style.width = d.ram_pct + '%';
      document.getElementById('hdr-ram').textContent = d.ram_pct + '%';
      document.getElementById('hdr-ram-pill').style.display = '';
    }
    if (d.cpu_pct != null) {
      document.getElementById('s-cpu').textContent = d.cpu_pct + '%';
      document.getElementById('s-cpu-bar').style.width = d.cpu_pct + '%';
    }
  }).catch(function(){});
}
refreshStatus();
setInterval(refreshStatus, 10000);

// ── Todos ─────────────────────────────────────────────────────────────────────
function refreshTodos() {
  fetch('/api/todos').then(function(r){ return r.json(); }).then(function(d) {
    var list = document.getElementById('todo-list');
    list.innerHTML = '';
    if (!d.pending.length && !d.done.length) {
      list.innerHTML = '<div style="font-size:10px;color:var(--dim2)">No todos</div>';
    }
    d.pending.forEach(function(t) {
      var el = document.createElement('div');
      el.className = 'todo-item';
      el.innerHTML = '<div class="todo-cb" onclick="doneTodo(\'' + esc(t.text) + '\')"></div>' +
        '<span class="todo-text">' + esc(t.text) + '</span>' +
        '<button class="todo-del" onclick="delTodo(\'' + esc(t.text) + '\')">×</button>';
      list.appendChild(el);
    });
    d.done.forEach(function(t) {
      var el = document.createElement('div');
      el.className = 'todo-item';
      el.innerHTML = '<div class="todo-cb done"></div><span class="todo-text done">' + esc(t.text) + '</span>';
      list.appendChild(el);
    });
    var rec = document.getElementById('rec-list');
    rec.innerHTML = '';
    if (!d.recurring.length) {
      rec.innerHTML = '<div style="font-size:10px;color:var(--dim2)">No recurring todos</div>';
    }
    d.recurring.forEach(function(r) {
      var el = document.createElement('div');
      el.className = 'rec-item' + (r.due ? ' rec-due' : '');
      el.innerHTML = '<span class="rec-badge">' + esc(r.label) + '</span><span>' + esc(r.text) + (r.due ? ' ←' : '') + '</span>';
      rec.appendChild(el);
    });
  }).catch(function(){});
}
refreshTodos();

function addTodoFromInput() {
  var v = document.getElementById('todo-input').value.trim();
  if (!v) return;
  fetch('/api/todo/add', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({text:v})})
    .then(function(){ document.getElementById('todo-input').value=''; refreshTodos(); });
}
function doneTodo(t) {
  fetch('/api/todo/complete', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({text:t})})
    .then(refreshTodos);
}
function delTodo(t) {
  fetch('/api/todo/remove', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({text:t})})
    .then(refreshTodos);
}
function esc(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;').replace(/'/g,'&#39;');
}

// ── TTS ───────────────────────────────────────────────────────────────────────
document.addEventListener('click', function(){ if('speechSynthesis' in window) speechSynthesis.resume(); }, {once:true});

function toggleTTS() {
  ttsOn = !ttsOn;
  var btn = document.getElementById('tts-btn');
  btn.textContent = ttsOn ? 'TTS ON' : 'TTS OFF';
  btn.classList.toggle('on', ttsOn);
  if (!ttsOn) speechSynthesis.cancel();
}

function speakText(text) {
  if (!ttsOn || !text || !window.speechSynthesis) return;
  var clean = text.replace(/#+ /g,'').replace(/[*_]+/g,'').replace(/`[^`]*`/g,'').replace(/\n+/g,'. ').trim();
  if (!clean) return;
  speechSynthesis.cancel();
  var u = new SpeechSynthesisUtterance(clean);
  u.rate = 1.05; u.lang = 'en-US';
  var voices = speechSynthesis.getVoices();
  var v = voices.find(function(x){ return x.lang.startsWith('en') && x.localService; });
  if (v) u.voice = v;
  u.onstart = function(){ document.getElementById('voice-btn').classList.add('speaking'); };
  u.onend = u.onerror = function(){ document.getElementById('voice-btn').classList.remove('speaking'); };
  setTimeout(function(){ speechSynthesis.speak(u); }, 50);
}

// ── STT ───────────────────────────────────────────────────────────────────────
var SR = window.SpeechRecognition || window.webkitSpeechRecognition;
if (SR) {
  /* iOS Safari requires HTTPS for SpeechRecognition; new SR() throws
     SecurityError on plain HTTP — wrap so the crash doesn't kill the script */
  try {
    recognition = new SR();
    recognition.continuous = false;
    recognition.interimResults = true;
    recognition.lang = 'en-US';
    recognition.onresult = function(e) {
      var t = Array.from(e.results).map(function(r){return r[0].transcript;}).join('');
      document.getElementById('msg-input').value = t;
      if (e.results[e.results.length-1].isFinal) recognition.stop();
    };
    recognition.onend = function() {
      listening = false;
      document.getElementById('voice-btn').classList.remove('listening');
      document.getElementById('voice-btn').textContent = '🎤';
      var v = document.getElementById('msg-input').value.trim();
      if (v && !generating) setTimeout(sendMessage, 150);
    };
    recognition.onerror = function() {
      listening = false;
      document.getElementById('voice-btn').classList.remove('listening');
      document.getElementById('voice-btn').textContent = '🎤';
    };
  } catch(e) { recognition = null; }
}

function toggleVoice() {
  if (!recognition) { alert('Speech recognition not supported. Use HTTPS + Chrome/Safari.'); return; }
  if (listening) {
    recognition.stop();
  } else {
    document.getElementById('msg-input').value = '';
    recognition.start();
    listening = true;
    document.getElementById('voice-btn').classList.add('listening');
    document.getElementById('voice-btn').textContent = '🔴';
  }
}

// auto-resize textarea
document.getElementById('msg-input').addEventListener('input', function() {
  this.style.height = 'auto';
  this.style.height = Math.min(this.scrollHeight, 100) + 'px';
});
</script>
</body>
</html>"""


@app.route("/login", methods=["GET", "POST"])
def login():
    error = False
    if request.method == "POST":
        if request.form.get("password") == _password:
            session["authenticated"] = True
            return redirect(url_for("index"))
        error = True
    if not _password:
        session["authenticated"] = True
        return redirect(url_for("index"))
    return render_template_string(LOGIN_HTML, error=error)


@app.route("/")
@login_required
def index():
    return render_template_string(DASHBOARD_HTML)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    global _password

    parser = argparse.ArgumentParser(description="Sage web chat interface")
    parser.add_argument("--host",     default="0.0.0.0", help="Host to bind (default: 0.0.0.0)")
    parser.add_argument("--port",     default=5000, type=int, help="Port (default: 5000)")
    parser.add_argument("--password", default="", help="Dashboard password (default: none)")
    parser.add_argument("--ssl",      action="store_true", help="Enable HTTPS with self-signed cert")
    parser.add_argument("--cert",     default=str(Path.home() / "sage_ssl" / "cert.pem"), help="SSL cert path")
    parser.add_argument("--key",      default=str(Path.home() / "sage_ssl" / "key.pem"),  help="SSL key path")
    args = parser.parse_args()

    _password = args.password

    print("Initialising Sage...")
    init_sage()

    # SSL setup
    ssl_context = None
    proto = "http"
    if args.ssl:
        cert_path = Path(args.cert)
        key_path  = Path(args.key)
        if not cert_path.exists() or not key_path.exists():
            print(f"[warn] SSL cert/key not found at {cert_path}")
            print("[info] Generate with: python3 sage_web.py --generate-ssl")
            print("[info] Falling back to HTTP")
        else:
            ssl_context = (str(cert_path), str(key_path))
            proto = "https"

    print(f"\n✓ Sage web interface ready")
    print(f"  Local:     {proto}://localhost:{args.port}")
    print(f"  Network:   {proto}://<pi-ip>:{args.port}")
    print(f"  Password:  {'set' if _password else 'none (open access)'}")
    print(f"  HTTPS:     {'enabled' if ssl_context else 'disabled (run with --ssl after generating cert)'}")
    print(f"  Main model: {_main_model}")
    print(f"\nPress Ctrl+C to stop\n")

    socketio.run(app, host=args.host, port=args.port, debug=False,
                 allow_unsafe_werkzeug=True,
                 ssl_context=ssl_context if ssl_context else None)


if __name__ == "__main__":
    main()
