"""
PCP Assistant — Production AI Chat Application
================================================
A professional, single-file Flask application with premium UI.
Built by Peddoju Chandra Pardhu.

Run:
    pip install -r requirements.txt
    python main.py
"""

import os
import sys
import json
import uuid
import time
import secrets
import sqlite3
import base64
import logging
from datetime import datetime, timedelta
from functools import wraps
from typing import Optional

import bcrypt
import requests
from dotenv import load_dotenv
from flask import (
    Flask, request, jsonify, Response, session,
    redirect, g, stream_with_context
)

# ═══════════════════════════════════════════════════════════════
#  CONFIGURATION
# ═══════════════════════════════════════════════════════════════

load_dotenv(override=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("pcp")


class Config:
    """Centralised application configuration — all values from environment."""
    SECRET_KEY: str = os.getenv("SECRET_KEY", secrets.token_hex(32))
    DATABASE: str = os.getenv("DATABASE", "pcp_assistant.db")
    OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "")
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"
    DEFAULT_MODEL: str = os.getenv("DEFAULT_MODEL", "openai/gpt-4o-mini")
    HUGGINGFACE_TOKEN: str = os.getenv("HUGGINGFACE_TOKEN", "")
    GOOGLE_CLIENT_ID: str = os.getenv("GOOGLE_CLIENT_ID", "")
    GOOGLE_CLIENT_SECRET: str = os.getenv("GOOGLE_CLIENT_SECRET", "")
    MAX_LOGIN_ATTEMPTS: int = 5
    LOGIN_COOLDOWN: int = 300  # seconds


DEFAULT_SYSTEM_PROMPT = (
    "You are PCP Assistant, a helpful and creative AI assistant created by "
    "Peddoju Chandra Pardhu. Answer concisely and clearly. "
    "Use Markdown formatting and code blocks where appropriate."
)

# ═══════════════════════════════════════════════════════════════
#  DATABASE LAYER
# ═══════════════════════════════════════════════════════════════

def get_db() -> sqlite3.Connection:
    """Return the per-request database connection (cached on `g`)."""
    if "db" not in g:
        g.db = sqlite3.connect(Config.DATABASE)
        g.db.row_factory = sqlite3.Row
        g.db.execute("PRAGMA journal_mode=WAL")
        g.db.execute("PRAGMA foreign_keys=ON")
    return g.db


def close_db(_exc=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    """Create all tables if they don't already exist."""
    db = sqlite3.connect(Config.DATABASE)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id            TEXT PRIMARY KEY,
            username      TEXT UNIQUE NOT NULL,
            email         TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            avatar_url    TEXT DEFAULT '',
            google_id     TEXT DEFAULT '',
            created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS chats (
            id         TEXT PRIMARY KEY,
            user_id    TEXT NOT NULL,
            title      TEXT DEFAULT 'New Chat',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS messages (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            chat_id   TEXT NOT NULL,
            role      TEXT NOT NULL CHECK(role IN ('system','user','assistant')),
            content   TEXT NOT NULL,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (chat_id) REFERENCES chats(id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS settings (
            user_id       TEXT PRIMARY KEY,
            theme         TEXT DEFAULT 'dark',
            ai_provider   TEXT DEFAULT 'openrouter',
            model         TEXT DEFAULT 'openai/gpt-4o-mini',
            temperature   REAL DEFAULT 0.7,
            max_tokens    INTEGER DEFAULT 2048,
            system_prompt TEXT DEFAULT '',
            tts_voice     TEXT DEFAULT '',
            tts_speed     REAL DEFAULT 1.0,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_chats_user    ON chats(user_id);
        CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages(chat_id);
    """)
    db.close()
    log.info("Database initialised: %s", Config.DATABASE)

# ═══════════════════════════════════════════════════════════════
#  FLASK APPLICATION
# ═══════════════════════════════════════════════════════════════

app = Flask(__name__, static_folder=None)
app.config["SECRET_KEY"] = Config.SECRET_KEY
app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(days=30)
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.teardown_appcontext(close_db)

init_db()

# ═══════════════════════════════════════════════════════════════
#  SECURITY UTILITIES
# ═══════════════════════════════════════════════════════════════

_login_attempts: dict[str, tuple[int, float]] = {}


def _check_rate_limit(ip: str) -> bool:
    now = time.time()
    if ip in _login_attempts:
        attempts, first = _login_attempts[ip]
        if now - first > Config.LOGIN_COOLDOWN:
            _login_attempts[ip] = (0, now)
            return True
        return attempts < Config.MAX_LOGIN_ATTEMPTS
    return True


def _record_attempt(ip: str):
    now = time.time()
    if ip not in _login_attempts:
        _login_attempts[ip] = (1, now)
    else:
        a, f = _login_attempts[ip]
        _login_attempts[ip] = (a + 1, f)


def _clear_attempts(ip: str):
    _login_attempts.pop(ip, None)


def hash_password(pw: str) -> str:
    return bcrypt.hashpw(pw.encode(), bcrypt.gensalt()).decode()


def check_password(pw: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(pw.encode(), hashed.encode())
    except Exception:
        return False


def login_required(f):
    """Decorator: redirect to /login or return 401 JSON for API calls."""
    @wraps(f)
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            if request.is_json or request.accept_mimetypes.best == "text/event-stream":
                return jsonify({"error": "Authentication required"}), 401
            return redirect("/login")
        return f(*args, **kwargs)
    return wrapper


@app.before_request
def _ensure_csrf():
    if "csrf_token" not in session:
        session["csrf_token"] = secrets.token_hex(32)

# ═══════════════════════════════════════════════════════════════
#  AI PROVIDER ABSTRACTION
# ═══════════════════════════════════════════════════════════════

class OpenRouterProvider:
    """Streaming chat completions via OpenRouter."""

    def __init__(self, api_key: str):
        self.api_key = api_key

    def chat_stream(self, messages: list, model: str = "",
                    temperature: float = 0.7, max_tokens: int = 2048):
        """Yield content chunks from a streaming response."""
        model = model or Config.DEFAULT_MODEL
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8080",
        }
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        try:
            resp = requests.post(
                f"{Config.OPENROUTER_BASE_URL}/chat/completions",
                headers=headers, json=payload, stream=True, timeout=120,
            )
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                decoded = line.decode("utf-8", errors="replace")
                if decoded.startswith("data: "):
                    data_str = decoded[6:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        data = json.loads(data_str)
                        content = (
                            data.get("choices", [{}])[0]
                            .get("delta", {})
                            .get("content", "")
                        )
                        if content:
                            yield content
                    except json.JSONDecodeError:
                        continue
        except requests.RequestException as exc:
            yield f"\n\n**Error communicating with AI provider:** {exc}"


def get_provider() -> OpenRouterProvider:
    return OpenRouterProvider(Config.OPENROUTER_API_KEY)

# ═══════════════════════════════════════════════════════════════
#  IMAGE GENERATION SERVICE
# ═══════════════════════════════════════════════════════════════

_IMAGE_MODELS = {
    "flux": "black-forest-labs/FLUX.1-schnell",
    "sdxl": "stabilityai/stable-diffusion-xl-base-1.0",
    "stable_diffusion": "runwayml/stable-diffusion-v1-5",
}


def generate_image(prompt: str, model_name: str = "flux"):
    """Return (base64_string, error_message). One will be None."""
    token = Config.HUGGINGFACE_TOKEN
    if not token:
        return None, "HuggingFace token not configured. Add HUGGINGFACE_TOKEN to .env"
    model_name = model_name if model_name in _IMAGE_MODELS else "flux"
    model_id = _IMAGE_MODELS[model_name]
    url = f"https://api-inference.huggingface.co/models/{model_id}"
    try:
        resp = requests.post(
            url,
            headers={"Authorization": f"Bearer {token}"},
            json={"inputs": prompt},
            timeout=120,
        )
        if resp.status_code == 200 and len(resp.content) > 100:
            return base64.b64encode(resp.content).decode(), None
        if resp.status_code == 503:
            return None, "Model is loading — please retry in ~30 seconds."
        if resp.status_code == 401:
            return None, "Invalid HuggingFace token."
        return None, f"HuggingFace API error {resp.status_code}"
    except requests.Timeout:
        return None, "Request timed out. The model may be loading."
    except Exception as exc:
        return None, str(exc)

# ═══════════════════════════════════════════════════════════════
#  AUTH PAGES (HTML)
# ═══════════════════════════════════════════════════════════════

AUTH_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>PCP Assistant</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{
  min-height:100vh;display:flex;align-items:center;justify-content:center;
  font-family:'Inter',system-ui,sans-serif;
  background:#0b1120;
  background-image:
    radial-gradient(ellipse 80% 60% at 20% 30%, rgba(59,130,246,0.12), transparent),
    radial-gradient(ellipse 60% 50% at 80% 70%, rgba(139,92,246,0.10), transparent);
  color:#e2e8f0;overflow:hidden;
}
.auth-card{
  width:100%;max-width:440px;margin:20px;
  background:rgba(15,23,42,0.75);
  backdrop-filter:blur(24px);-webkit-backdrop-filter:blur(24px);
  border:1px solid rgba(255,255,255,0.08);
  border-radius:20px;padding:40px 36px;
  box-shadow:0 25px 60px rgba(0,0,0,0.4);
  animation:cardIn .5s ease both;
}
@keyframes cardIn{from{opacity:0;transform:translateY(20px) scale(.97)}to{opacity:1;transform:none}}
.logo{text-align:center;margin-bottom:28px}
.logo h1{font-size:28px;font-weight:800;
  background:linear-gradient(135deg,#3b82f6,#8b5cf6);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;
  background-clip:text;
}
.logo p{font-size:14px;color:#64748b;margin-top:4px}
.tabs{display:flex;gap:4px;background:rgba(255,255,255,0.04);border-radius:12px;padding:4px;margin-bottom:28px}
.tab{flex:1;padding:10px;text-align:center;border-radius:10px;cursor:pointer;font-size:14px;font-weight:600;color:#64748b;transition:all .2s}
.tab.active{background:rgba(59,130,246,0.15);color:#3b82f6}
.tab:hover:not(.active){color:#94a3b8}
.form{display:none;flex-direction:column;gap:16px}
.form.active{display:flex}
.field{display:flex;flex-direction:column;gap:6px}
.field label{font-size:13px;font-weight:500;color:#94a3b8}
.field input{
  padding:12px 14px;border-radius:10px;border:1px solid rgba(255,255,255,0.08);
  background:rgba(255,255,255,0.04);color:#e2e8f0;font-size:14px;
  transition:border-color .2s,box-shadow .2s;outline:none;
}
.field input:focus{border-color:rgba(59,130,246,0.5);box-shadow:0 0 0 3px rgba(59,130,246,0.1)}
.field input::placeholder{color:#475569}
.remember{display:flex;align-items:center;gap:8px;font-size:13px;color:#94a3b8}
.remember input[type=checkbox]{accent-color:#3b82f6;width:16px;height:16px}
.submit-btn{
  padding:12px;border:none;border-radius:10px;font-size:14px;font-weight:700;
  cursor:pointer;transition:all .2s;color:white;
  background:linear-gradient(135deg,#3b82f6,#6366f1);
  box-shadow:0 4px 15px rgba(59,130,246,0.25);
}
.submit-btn:hover{transform:translateY(-1px);box-shadow:0 6px 20px rgba(59,130,246,0.35)}
.submit-btn:active{transform:translateY(0)}
.submit-btn:disabled{opacity:.6;cursor:not-allowed;transform:none}
.google-btn{
  display:flex;align-items:center;justify-content:center;gap:10px;
  padding:12px;border-radius:10px;border:1px solid rgba(255,255,255,0.1);
  background:rgba(255,255,255,0.04);color:#e2e8f0;font-size:14px;font-weight:500;
  cursor:pointer;transition:all .2s;
}
.google-btn:hover{background:rgba(255,255,255,0.07)}
.divider{display:flex;align-items:center;gap:12px;color:#475569;font-size:12px}
.divider::before,.divider::after{content:'';flex:1;height:1px;background:rgba(255,255,255,0.08)}
.msg-box{padding:10px 14px;border-radius:8px;font-size:13px;display:none;animation:fadeIn .3s ease}
.msg-box.error{display:block;background:rgba(239,68,68,0.1);color:#fca5a5;border:1px solid rgba(239,68,68,0.2)}
.msg-box.success{display:block;background:rgba(16,185,129,0.1);color:#6ee7b7;border:1px solid rgba(16,185,129,0.2)}
@keyframes fadeIn{from{opacity:0}to{opacity:1}}
.forgot{text-align:right}
.forgot a{font-size:12px;color:#3b82f6;text-decoration:none}
.forgot a:hover{text-decoration:underline}
</style>
</head>
<body>
<div class="auth-card">
  <div class="logo">
    <h1>PCP Assistant</h1>
    <p>Your intelligent AI companion</p>
  </div>

  <div class="tabs">
    <div class="tab active" data-tab="login">Sign In</div>
    <div class="tab" data-tab="register">Create Account</div>
  </div>

  <div id="msgBox" class="msg-box"></div>

  <!-- Login Form -->
  <form class="form active" id="loginForm">
    <div class="field">
      <label>Email</label>
      <input type="email" id="loginEmail" placeholder="you@example.com" required autocomplete="email"/>
    </div>
    <div class="field">
      <label>Password</label>
      <input type="password" id="loginPassword" placeholder="Enter your password" required autocomplete="current-password"/>
    </div>
    <div style="display:flex;justify-content:space-between;align-items:center">
      <label class="remember"><input type="checkbox" id="rememberMe"/> Remember me</label>
      <div class="forgot"><a href="#" onclick="alert('Contact admin to reset your password.')">Forgot?</a></div>
    </div>
    <button type="submit" class="submit-btn" id="loginBtn">Sign In</button>
    <div class="divider">or</div>
    <button type="button" class="google-btn" id="googleBtn" style="__GOOGLE_DISPLAY__">
      <svg width="18" height="18" viewBox="0 0 48 48"><path fill="#4285F4" d="M24 9.5c3.54 0 6.71 1.22 9.21 3.6l6.85-6.85C35.9 2.38 30.47 0 24 0 14.62 0 6.51 5.38 2.56 13.22l7.98 6.19C12.43 13.72 17.74 9.5 24 9.5z"/><path fill="#34A853" d="M46.98 24.55c0-1.57-.15-3.09-.38-4.55H24v9.02h12.94c-.58 2.96-2.26 5.48-4.78 7.18l7.73 6c4.51-4.18 7.09-10.36 7.09-17.65z"/><path fill="#FBBC05" d="M10.53 28.59a14.5 14.5 0 010-9.18l-7.98-6.19a24.03 24.03 0 000 21.56l7.98-6.19z"/><path fill="#EA4335" d="M24 48c6.48 0 11.93-2.13 15.89-5.81l-7.73-6c-2.15 1.45-4.92 2.3-8.16 2.3-6.26 0-11.57-4.22-13.47-9.91l-7.98 6.19C6.51 42.62 14.62 48 24 48z"/></svg>
      Continue with Google
    </button>
  </form>

  <!-- Register Form -->
  <form class="form" id="registerForm">
    <div class="field">
      <label>Username</label>
      <input type="text" id="regUsername" placeholder="Choose a username" required minlength="3" autocomplete="username"/>
    </div>
    <div class="field">
      <label>Email</label>
      <input type="email" id="regEmail" placeholder="you@example.com" required autocomplete="email"/>
    </div>
    <div class="field">
      <label>Password</label>
      <input type="password" id="regPassword" placeholder="At least 6 characters" required minlength="6" autocomplete="new-password"/>
    </div>
    <div class="field">
      <label>Confirm Password</label>
      <input type="password" id="regConfirm" placeholder="Repeat your password" required autocomplete="new-password"/>
    </div>
    <button type="submit" class="submit-btn" id="regBtn">Create Account</button>
  </form>
</div>

<script>
const tabs=document.querySelectorAll('.tab');
const forms=document.querySelectorAll('.form');
const msgBox=document.getElementById('msgBox');

function showMsg(text,type){msgBox.textContent=text;msgBox.className='msg-box '+type;setTimeout(()=>msgBox.className='msg-box',5000)}

tabs.forEach(t=>t.addEventListener('click',()=>{
  tabs.forEach(x=>x.classList.remove('active'));
  t.classList.add('active');
  forms.forEach(f=>f.classList.remove('active'));
  document.getElementById(t.dataset.tab==='login'?'loginForm':'registerForm').classList.add('active');
  msgBox.className='msg-box';
}));

document.getElementById('loginForm').addEventListener('submit',async e=>{
  e.preventDefault();
  const btn=document.getElementById('loginBtn');
  btn.disabled=true;btn.textContent='Signing in...';
  try{
    const r=await fetch('/login',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({email:document.getElementById('loginEmail').value.trim(),password:document.getElementById('loginPassword').value,remember_me:document.getElementById('rememberMe').checked})});
    const d=await r.json();
    if(d.success){showMsg('Login successful!','success');setTimeout(()=>window.location.href='/chat',500)}
    else showMsg(d.error||'Login failed','error');
  }catch(err){showMsg('Network error','error')}
  btn.disabled=false;btn.textContent='Sign In';
});

document.getElementById('registerForm').addEventListener('submit',async e=>{
  e.preventDefault();
  const pw=document.getElementById('regPassword').value;
  if(pw!==document.getElementById('regConfirm').value){showMsg('Passwords do not match','error');return}
  const btn=document.getElementById('regBtn');
  btn.disabled=true;btn.textContent='Creating account...';
  try{
    const r=await fetch('/register',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({username:document.getElementById('regUsername').value.trim(),email:document.getElementById('regEmail').value.trim(),password:pw})});
    const d=await r.json();
    if(d.success){showMsg('Account created!','success');setTimeout(()=>window.location.href='/chat',500)}
    else showMsg(d.error||'Registration failed','error');
  }catch(err){showMsg('Network error','error')}
  btn.disabled=false;btn.textContent='Create Account';
});

document.getElementById('googleBtn').addEventListener('click',()=>{
  const clientId='__GOOGLE_CLIENT_ID__';
  if(!clientId){showMsg('Google login not configured','error');return}
  window.location.href='/auth/google?redirect=true';
});
</script>
</body>
</html>"""

# ═══════════════════════════════════════════════════════════════
#  MAIN CHAT PAGE (HTML/CSS/JS)
# ═══════════════════════════════════════════════════════════════

MAIN_PAGE = r"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>PCP Assistant</title>
<meta name="description" content="PCP Assistant — AI-powered chat assistant"/>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/styles/atom-one-dark.min.css">
<script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/highlight.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/dompurify/3.0.6/purify.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.246/pdf.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/mammoth/1.4.2/mammoth.browser.min.js"></script>
<style>
/* ── Reset & Base ────────────────────────────────────────── */
*{margin:0;padding:0;box-sizing:border-box}
:root,[data-theme="dark"]{
  --bg-primary:#0b1120;--bg-secondary:#0f172a;--bg-elevated:#162032;
  --surface:rgba(255,255,255,0.035);--surface-hover:rgba(255,255,255,0.065);
  --border:rgba(255,255,255,0.07);--border-strong:rgba(255,255,255,0.12);
  --text-primary:#e2e8f0;--text-secondary:#94a3b8;--text-muted:#64748b;
  --accent:#3b82f6;--accent-hover:#2563eb;--accent-glow:rgba(59,130,246,0.15);
  --success:#10b981;--danger:#ef4444;--warning:#f59e0b;
  --user-gradient:linear-gradient(135deg,#3b82f6 0%,#6366f1 100%);
  --ai-bg:rgba(255,255,255,0.03);
  --code-bg:#0d1117;--code-header:#161b22;
  --sidebar-bg:rgba(15,23,42,0.65);
  --input-bg:rgba(255,255,255,0.04);
  --scrollbar-thumb:rgba(255,255,255,0.1);
  --shadow-sm:0 1px 3px rgba(0,0,0,0.2);
  --shadow-md:0 4px 15px rgba(0,0,0,0.25);
  --shadow-lg:0 20px 50px rgba(0,0,0,0.4);
}
[data-theme="light"]{
  --bg-primary:#f8fafc;--bg-secondary:#ffffff;--bg-elevated:#ffffff;
  --surface:rgba(0,0,0,0.025);--surface-hover:rgba(0,0,0,0.05);
  --border:rgba(0,0,0,0.08);--border-strong:rgba(0,0,0,0.14);
  --text-primary:#0f172a;--text-secondary:#475569;--text-muted:#94a3b8;
  --accent:#2563eb;--accent-hover:#1d4ed8;--accent-glow:rgba(37,99,235,0.1);
  --success:#059669;--danger:#dc2626;--warning:#d97706;
  --user-gradient:linear-gradient(135deg,#2563eb 0%,#4f46e5 100%);
  --ai-bg:rgba(0,0,0,0.02);
  --code-bg:#f6f8fa;--code-header:#e2e8f0;
  --sidebar-bg:rgba(255,255,255,0.85);
  --input-bg:rgba(0,0,0,0.03);
  --scrollbar-thumb:rgba(0,0,0,0.15);
  --shadow-sm:0 1px 3px rgba(0,0,0,0.06);
  --shadow-md:0 4px 15px rgba(0,0,0,0.08);
  --shadow-lg:0 20px 50px rgba(0,0,0,0.12);
}
html,body{height:100%;font-family:'Inter',system-ui,sans-serif;background:var(--bg-primary);color:var(--text-primary)}
::-webkit-scrollbar{width:6px}
::-webkit-scrollbar-track{background:transparent}
::-webkit-scrollbar-thumb{background:var(--scrollbar-thumb);border-radius:3px}
a{color:var(--accent);text-decoration:none}
button{font-family:inherit;cursor:pointer}
input,textarea,select{font-family:inherit}

/* ── Layout ──────────────────────────────────────────────── */
.app{display:flex;height:100vh;overflow:hidden}
.sidebar{
  width:300px;min-width:300px;display:flex;flex-direction:column;
  background:var(--sidebar-bg);backdrop-filter:blur(20px);-webkit-backdrop-filter:blur(20px);
  border-right:1px solid var(--border);transition:all .3s cubic-bezier(.4,0,.2,1);overflow:hidden;
  z-index:30;
}
.sidebar.collapsed{width:0;min-width:0;border-right:none;padding:0;overflow:hidden}
.sidebar-overlay{display:none;position:fixed;inset:0;background:rgba(0,0,0,0.5);z-index:25;backdrop-filter:blur(2px)}
.main{flex:1;display:flex;flex-direction:column;min-width:0;background:var(--bg-primary)}

/* ── Sidebar ─────────────────────────────────────────────── */
.sidebar-header{
  display:flex;align-items:center;justify-content:space-between;
  padding:16px 16px 12px;border-bottom:1px solid var(--border);flex-shrink:0;
}
.sidebar-brand{display:flex;align-items:center;gap:10px}
.sidebar-brand h1{
  font-size:18px;font-weight:800;
  background:linear-gradient(135deg,#3b82f6,#8b5cf6);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;
}
.collapse-btn{
  width:32px;height:32px;border:none;border-radius:8px;
  background:var(--surface);color:var(--text-secondary);
  display:flex;align-items:center;justify-content:center;
  transition:all .2s;font-size:16px;
}
.collapse-btn:hover{background:var(--surface-hover);color:var(--text-primary)}
.new-chat-btn{
  margin:12px 14px 8px;padding:11px;border:none;border-radius:10px;
  background:var(--user-gradient);color:white;font-size:14px;font-weight:600;
  box-shadow:0 4px 12px rgba(59,130,246,0.25);transition:all .2s;
  display:flex;align-items:center;justify-content:center;gap:8px;flex-shrink:0;
}
.new-chat-btn:hover{transform:translateY(-1px);box-shadow:0 6px 20px rgba(59,130,246,0.35)}
.search-wrap{padding:4px 14px 8px;flex-shrink:0}
.search-wrap input{
  width:100%;padding:9px 12px 9px 34px;border-radius:8px;border:1px solid var(--border);
  background:var(--input-bg);color:var(--text-primary);font-size:13px;outline:none;
  transition:border-color .2s;
}
.search-wrap input:focus{border-color:var(--accent)}
.search-wrap{position:relative}
.search-wrap .search-icon{position:absolute;left:24px;top:50%;transform:translateY(-50%);color:var(--text-muted);font-size:13px;pointer-events:none}
.chat-list{flex:1;overflow-y:auto;padding:4px 8px}
.chat-group-label{padding:8px 10px 4px;font-size:11px;font-weight:600;color:var(--text-muted);text-transform:uppercase;letter-spacing:.5px}
.chat-item{
  position:relative;display:flex;align-items:center;gap:10px;
  padding:10px 12px;border-radius:10px;cursor:pointer;
  transition:all .15s;color:var(--text-secondary);margin-bottom:2px;
}
.chat-item:hover{background:var(--surface-hover);color:var(--text-primary)}
.chat-item.active{background:var(--accent-glow);color:var(--text-primary)}
.chat-item .chat-icon{font-size:15px;flex-shrink:0;opacity:.6}
.chat-item .chat-name{flex:1;min-width:0;font-size:13px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.chat-item .chat-dots{
  opacity:0;width:28px;height:28px;border-radius:6px;border:none;
  background:transparent;color:var(--text-muted);display:flex;
  align-items:center;justify-content:center;transition:all .15s;flex-shrink:0;font-size:16px;
}
.chat-item:hover .chat-dots{opacity:1}
.chat-item .chat-dots:hover{background:var(--surface);color:var(--text-primary)}
.chat-menu{
  display:none;position:absolute;right:8px;top:40px;
  background:var(--bg-elevated);border:1px solid var(--border-strong);
  border-radius:10px;min-width:150px;padding:4px;
  box-shadow:var(--shadow-lg);z-index:50;
}
.chat-menu.open{display:block}
.chat-menu button{
  display:flex;align-items:center;gap:8px;width:100%;padding:8px 12px;
  border:none;border-radius:6px;background:transparent;
  color:var(--text-secondary);font-size:13px;transition:all .15s;text-align:left;
}
.chat-menu button:hover{background:var(--surface-hover);color:var(--text-primary)}
.chat-menu button.danger:hover{background:rgba(239,68,68,0.1);color:#fca5a5}
.sidebar-footer{
  border-top:1px solid var(--border);padding:12px 14px;flex-shrink:0;
}
.user-card{
  display:flex;align-items:center;gap:10px;padding:8px 10px;
  border-radius:10px;background:var(--surface);
}
.user-avatar{
  width:34px;height:34px;border-radius:10px;
  background:var(--user-gradient);color:white;font-weight:700;font-size:14px;
  display:flex;align-items:center;justify-content:center;flex-shrink:0;
}
.user-info{flex:1;min-width:0}
.user-info .name{font-size:13px;font-weight:600;color:var(--text-primary);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.user-info .email{font-size:11px;color:var(--text-muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.sidebar-actions{display:flex;gap:4px;flex-shrink:0}
.sidebar-actions button{
  width:32px;height:32px;border:none;border-radius:8px;
  background:transparent;color:var(--text-muted);font-size:15px;
  display:flex;align-items:center;justify-content:center;transition:all .15s;
}
.sidebar-actions button:hover{background:var(--surface-hover);color:var(--text-primary)}

/* ── Topbar ──────────────────────────────────────────────── */
.topbar{
  display:flex;align-items:center;gap:12px;
  padding:10px 20px;border-bottom:1px solid var(--border);
  background:var(--bg-secondary);flex-shrink:0;min-height:52px;
}
.menu-toggle{
  display:none;width:36px;height:36px;border:none;border-radius:8px;
  background:var(--surface);color:var(--text-secondary);font-size:18px;
  align-items:center;justify-content:center;transition:all .15s;
}
.menu-toggle:hover{background:var(--surface-hover)}
.chat-title-input{
  flex:1;background:transparent;border:1px solid transparent;padding:6px 10px;
  border-radius:8px;color:var(--text-primary);font-size:15px;font-weight:600;
  outline:none;transition:all .2s;min-width:0;
}
.chat-title-input:hover{border-color:var(--border)}
.chat-title-input:focus{border-color:var(--accent);background:var(--input-bg)}
.topbar-right{display:flex;align-items:center;gap:8px;flex-shrink:0}
.model-badge{
  padding:4px 10px;border-radius:6px;font-size:11px;font-weight:600;
  background:var(--accent-glow);color:var(--accent);white-space:nowrap;
}
.icon-toggle{
  width:34px;height:34px;border:none;border-radius:8px;
  background:var(--surface);color:var(--text-secondary);font-size:16px;
  display:flex;align-items:center;justify-content:center;transition:all .15s;
}
.icon-toggle:hover{background:var(--surface-hover);color:var(--text-primary)}

/* ── Messages Area ───────────────────────────────────────── */
.messages-area{flex:1;overflow-y:auto;position:relative}
.messages-wrap{max-width:780px;margin:0 auto;padding:20px 24px 100px;display:flex;flex-direction:column;gap:20px}

/* Welcome Screen */
.welcome{
  display:flex;flex-direction:column;align-items:center;justify-content:center;
  text-align:center;padding:80px 20px;animation:fadeIn .6s ease;
}
.welcome h2{
  font-size:32px;font-weight:800;margin-bottom:8px;
  background:linear-gradient(135deg,#3b82f6,#8b5cf6,#ec4899);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;
}
.welcome p{color:var(--text-muted);font-size:15px;margin-bottom:32px}
.suggestions{display:grid;grid-template-columns:repeat(2,1fr);gap:10px;max-width:520px;width:100%}
.suggestion{
  padding:14px 16px;border-radius:12px;border:1px solid var(--border);
  background:var(--surface);text-align:left;color:var(--text-secondary);
  font-size:13px;line-height:1.4;cursor:pointer;transition:all .2s;
}
.suggestion:hover{background:var(--surface-hover);color:var(--text-primary);border-color:var(--border-strong)}
.suggestion strong{display:block;color:var(--text-primary);font-size:14px;margin-bottom:2px}

/* Message Bubbles */
.message{display:flex;gap:14px;animation:msgIn .3s ease both}
@keyframes msgIn{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
.message.user{flex-direction:row-reverse}
.msg-avatar{
  width:32px;height:32px;border-radius:10px;flex-shrink:0;
  display:flex;align-items:center;justify-content:center;
  font-size:14px;font-weight:700;margin-top:2px;
}
.message.assistant .msg-avatar{background:var(--surface);color:var(--accent)}
.message.user .msg-avatar{background:var(--user-gradient);color:white}
.msg-content{max-width:min(70%,600px);min-width:60px}
.msg-bubble{
  padding:14px 18px;border-radius:16px;font-size:14px;line-height:1.65;
  word-break:break-word;position:relative;
}
.message.user .msg-bubble{
  background:var(--user-gradient);color:white;border-bottom-right-radius:6px;
}
.message.assistant .msg-bubble{
  background:var(--ai-bg);border:1px solid var(--border);
  border-bottom-left-radius:6px;
}
/* Markdown styles inside AI bubbles */
.msg-bubble h1,.msg-bubble h2,.msg-bubble h3{margin:14px 0 6px;font-weight:700}
.msg-bubble h1{font-size:20px}.msg-bubble h2{font-size:17px}.msg-bubble h3{font-size:15px}
.msg-bubble p{margin:6px 0}
.msg-bubble ul,.msg-bubble ol{margin:6px 0;padding-left:20px}
.msg-bubble li{margin:3px 0}
.msg-bubble blockquote{border-left:3px solid var(--accent);padding-left:12px;margin:8px 0;color:var(--text-secondary)}
.msg-bubble table{border-collapse:collapse;margin:8px 0;width:100%;font-size:13px}
.msg-bubble th,.msg-bubble td{border:1px solid var(--border);padding:6px 10px;text-align:left}
.msg-bubble th{background:var(--surface);font-weight:600}
.msg-bubble a{color:#60a5fa;text-decoration:underline}
.msg-bubble img{max-width:100%;border-radius:8px;margin:8px 0}

/* Code blocks */
.msg-bubble pre{margin:10px 0;border-radius:10px;overflow:hidden;background:var(--code-bg) !important;border:1px solid var(--border)}
.code-header{
  display:flex;align-items:center;justify-content:space-between;
  padding:6px 14px;background:var(--code-header);font-size:12px;color:var(--text-muted);
}
.copy-code-btn{
  padding:3px 10px;border:none;border-radius:4px;background:transparent;
  color:var(--text-muted);font-size:12px;cursor:pointer;transition:all .15s;
}
.copy-code-btn:hover{background:var(--surface);color:var(--text-primary)}
.msg-bubble pre code{display:block;padding:14px !important;font-family:'JetBrains Mono',monospace;font-size:13px;line-height:1.5;background:transparent !important;overflow-x:auto}
.msg-bubble code:not(pre code){
  padding:2px 6px;border-radius:4px;font-family:'JetBrains Mono',monospace;
  font-size:12px;background:var(--surface);border:1px solid var(--border);
}

/* Message actions */
.msg-actions{display:flex;gap:4px;margin-top:6px;opacity:0;transition:opacity .2s}
.message:hover .msg-actions{opacity:1}
.msg-action-btn{
  padding:4px 8px;border:none;border-radius:6px;background:transparent;
  color:var(--text-muted);font-size:12px;cursor:pointer;transition:all .15s;
  display:flex;align-items:center;gap:4px;
}
.msg-action-btn:hover{background:var(--surface);color:var(--text-primary)}
.msg-time{font-size:11px;color:var(--text-muted);margin-top:4px;opacity:0;transition:opacity .2s}
.message:hover .msg-time{opacity:1}

/* Typing Indicator */
.typing-indicator{display:flex;gap:5px;padding:12px 18px}
.typing-dot{width:8px;height:8px;border-radius:50%;background:var(--accent);opacity:.4;animation:typingBounce 1.2s ease-in-out infinite}
.typing-dot:nth-child(2){animation-delay:.15s}
.typing-dot:nth-child(3){animation-delay:.3s}
@keyframes typingBounce{0%,100%{transform:translateY(0);opacity:.4}50%{transform:translateY(-6px);opacity:1}}

/* Stream cursor */
.stream-cursor{display:inline-block;width:2px;height:16px;background:var(--accent);margin-left:2px;animation:blink 1s step-end infinite;vertical-align:text-bottom}
@keyframes blink{50%{opacity:0}}

/* Scroll-to-bottom */
.scroll-bottom{
  position:absolute;bottom:20px;left:50%;transform:translateX(-50%);
  width:36px;height:36px;border:1px solid var(--border);border-radius:50%;
  background:var(--bg-elevated);color:var(--text-secondary);font-size:16px;
  display:none;align-items:center;justify-content:center;
  cursor:pointer;box-shadow:var(--shadow-md);transition:all .2s;z-index:5;
}
.scroll-bottom:hover{background:var(--surface-hover);color:var(--text-primary)}
.scroll-bottom.visible{display:flex}

/* ── Input Area ──────────────────────────────────────────── */
.input-area{
  padding:12px 20px 16px;border-top:1px solid var(--border);
  background:var(--bg-secondary);flex-shrink:0;
}
.input-container{
  max-width:780px;margin:0 auto;display:flex;align-items:flex-end;gap:8px;
  background:var(--input-bg);border:1px solid var(--border);border-radius:14px;
  padding:8px 12px;transition:border-color .2s;
}
.input-container:focus-within{border-color:var(--accent)}
.input-left{display:flex;align-items:center;gap:4px;flex-shrink:0}
.input-icon-btn{
  width:34px;height:34px;border:none;border-radius:8px;
  background:transparent;color:var(--text-muted);font-size:17px;
  display:flex;align-items:center;justify-content:center;transition:all .15s;flex-shrink:0;
}
.input-icon-btn:hover{background:var(--surface);color:var(--text-primary)}
.input-icon-btn.recording{color:var(--danger);animation:pulse 1.5s ease infinite}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.5}}
#messageInput{
  flex:1;border:none;outline:none;resize:none;
  background:transparent;color:var(--text-primary);font-size:14px;
  line-height:1.5;padding:6px 4px;max-height:180px;min-height:24px;
}
#messageInput::placeholder{color:var(--text-muted)}
.send-btn{
  width:34px;height:34px;border:none;border-radius:8px;
  background:var(--accent);color:white;font-size:16px;
  display:flex;align-items:center;justify-content:center;
  transition:all .2s;flex-shrink:0;opacity:.4;
}
.send-btn.active{opacity:1;box-shadow:0 2px 10px rgba(59,130,246,0.3)}
.send-btn.active:hover{background:var(--accent-hover);transform:scale(1.05)}
.input-footer{max-width:780px;margin:6px auto 0;display:flex;justify-content:space-between;align-items:center;font-size:11px;color:var(--text-muted)}

/* Image gen bar */
.image-bar{
  max-width:780px;margin:8px auto 0;display:none;
  align-items:center;gap:8px;padding:8px 12px;
  background:var(--surface);border-radius:10px;border:1px solid var(--border);
}
.image-bar.open{display:flex}
.image-bar input{
  flex:1;padding:8px 12px;border:1px solid var(--border);border-radius:8px;
  background:var(--input-bg);color:var(--text-primary);font-size:13px;outline:none;
}
.image-bar input:focus{border-color:var(--accent)}
.image-bar .gen-btn{
  padding:8px 16px;border:none;border-radius:8px;font-size:13px;font-weight:600;color:white;
  background:linear-gradient(135deg,#ec4899,#8b5cf6);cursor:pointer;transition:all .2s;white-space:nowrap;
}
.image-bar .gen-btn:hover{transform:translateY(-1px);box-shadow:0 4px 12px rgba(139,92,246,0.3)}

/* ── Settings Panel ──────────────────────────────────────── */
.settings-overlay{display:none;position:fixed;inset:0;background:rgba(0,0,0,0.5);z-index:90;backdrop-filter:blur(3px)}
.settings-overlay.open{display:block}
.settings-panel{
  position:fixed;right:-420px;top:0;bottom:0;width:400px;
  background:var(--bg-secondary);border-left:1px solid var(--border);
  z-index:100;transition:right .3s cubic-bezier(.4,0,.2,1);overflow-y:auto;
  box-shadow:var(--shadow-lg);
}
.settings-panel.open{right:0}
.settings-header{
  display:flex;align-items:center;justify-content:space-between;
  padding:20px 24px;border-bottom:1px solid var(--border);position:sticky;top:0;
  background:var(--bg-secondary);z-index:2;
}
.settings-header h2{font-size:18px;font-weight:700}
.settings-close{
  width:32px;height:32px;border:none;border-radius:8px;
  background:var(--surface);color:var(--text-secondary);font-size:18px;
  display:flex;align-items:center;justify-content:center;cursor:pointer;transition:all .15s;
}
.settings-close:hover{background:var(--surface-hover);color:var(--text-primary)}
.settings-section{padding:20px 24px;border-bottom:1px solid var(--border)}
.settings-section h3{font-size:14px;font-weight:600;color:var(--text-primary);margin-bottom:14px}
.setting-row{display:flex;flex-direction:column;gap:6px;margin-bottom:14px}
.setting-row label{font-size:12px;font-weight:500;color:var(--text-secondary)}
.setting-row select,.setting-row input[type=text],.setting-row input[type=password]{
  padding:9px 12px;border-radius:8px;border:1px solid var(--border);
  background:var(--input-bg);color:var(--text-primary);font-size:13px;outline:none;width:100%;
}
.setting-row select:focus,.setting-row input:focus{border-color:var(--accent)}
.setting-row input[type=range]{width:100%;accent-color:var(--accent)}
.range-labels{display:flex;justify-content:space-between;font-size:11px;color:var(--text-muted)}
.settings-btn-row{display:flex;gap:8px;margin-top:8px}
.settings-btn{
  padding:9px 16px;border-radius:8px;font-size:13px;font-weight:500;
  border:1px solid var(--border);background:var(--surface);
  color:var(--text-primary);cursor:pointer;transition:all .15s;flex:1;
}
.settings-btn:hover{background:var(--surface-hover)}
.settings-btn.danger{color:var(--danger);border-color:rgba(239,68,68,0.3)}
.settings-btn.danger:hover{background:rgba(239,68,68,0.1)}
.settings-btn.primary{background:var(--accent);color:white;border-color:var(--accent)}
.settings-btn.primary:hover{background:var(--accent-hover)}

/* ── Toast Notifications ─────────────────────────────────── */
.toast-container{position:fixed;bottom:20px;right:20px;z-index:200;display:flex;flex-direction:column;gap:8px}
.toast{
  padding:12px 18px;border-radius:10px;font-size:13px;font-weight:500;
  backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px);
  box-shadow:var(--shadow-md);animation:toastIn .3s ease;min-width:250px;
  display:flex;align-items:center;gap:10px;
}
.toast.success{background:rgba(16,185,129,0.15);color:#6ee7b7;border:1px solid rgba(16,185,129,0.2)}
.toast.error{background:rgba(239,68,68,0.15);color:#fca5a5;border:1px solid rgba(239,68,68,0.2)}
.toast.info{background:rgba(59,130,246,0.15);color:#93c5fd;border:1px solid rgba(59,130,246,0.2)}
@keyframes toastIn{from{opacity:0;transform:translateX(30px)}to{opacity:1;transform:none}}
@keyframes toastOut{from{opacity:1;transform:none}to{opacity:0;transform:translateX(30px)}}

/* ── Responsive ──────────────────────────────────────────── */
@media(max-width:900px){
  .sidebar{position:fixed;left:-300px;top:0;bottom:0;z-index:30}
  .sidebar.mobile-open{left:0}
  .sidebar-overlay.mobile-open{display:block}
  .menu-toggle{display:flex}
  .suggestions{grid-template-columns:1fr}
  .msg-content{max-width:85%}
  .settings-panel{width:100%;right:-100%}
}
@media(max-width:600px){
  .topbar{padding:8px 12px}
  .messages-wrap{padding:12px 12px 80px}
  .input-area{padding:8px 12px 12px}
  .msg-bubble{padding:10px 14px;font-size:13px}
  .welcome h2{font-size:24px}
}

/* ── Animations ──────────────────────────────────────────── */
@keyframes fadeIn{from{opacity:0}to{opacity:1}}
@keyframes slideIn{from{transform:translateX(-100%)}to{transform:none}}
</style>
</head>
<body>
<div class="app">
  <!-- Sidebar Overlay (mobile) -->
  <div class="sidebar-overlay" id="sidebarOverlay"></div>

  <!-- Sidebar -->
  <aside class="sidebar" id="sidebar">
    <div class="sidebar-header">
      <div class="sidebar-brand">
        <h1>PCP Assistant</h1>
      </div>
      <button class="collapse-btn" id="collapseBtn" title="Collapse sidebar">◀</button>
    </div>
    <button class="new-chat-btn" id="newChatBtn">＋ New Chat</button>
    <div class="search-wrap">
      <span class="search-icon">🔍</span>
      <input type="text" id="searchInput" placeholder="Search conversations..."/>
    </div>
    <div class="chat-list" id="chatList"></div>
    <div class="sidebar-footer">
      <div class="user-card">
        <div class="user-avatar" id="userAvatar">U</div>
        <div class="user-info">
          <div class="name" id="userName">User</div>
          <div class="email" id="userEmail">Loading...</div>
        </div>
        <div class="sidebar-actions">
          <button id="settingsBtn" title="Settings">⚙</button>
          <button id="logoutBtn" title="Logout">⏻</button>
        </div>
      </div>
    </div>
  </aside>

  <!-- Main Content -->
  <main class="main">
    <div class="topbar">
      <button class="menu-toggle" id="menuToggle">☰</button>
      <input class="chat-title-input" id="chatTitleInput" placeholder="New Chat" spellcheck="false"/>
      <div class="topbar-right">
        <span class="model-badge" id="modelBadge">GPT-4o Mini</span>
        <button class="icon-toggle" id="themeToggle" title="Toggle theme">🌙</button>
        <button class="icon-toggle" id="imageToggle" title="Image generator">🎨</button>
      </div>
    </div>

    <div class="messages-area" id="messagesArea">
      <div class="messages-wrap" id="messagesWrap">
        <div class="welcome" id="welcome">
          <h2>Hello! I'm PCP Assistant</h2>
          <p>How can I help you today?</p>
          <div class="suggestions">
            <div class="suggestion" data-prompt="Explain quantum computing in simple terms">
              <strong>Explain</strong> quantum computing simply
            </div>
            <div class="suggestion" data-prompt="Write a Python function to sort a list using merge sort">
              <strong>Write code</strong> for merge sort in Python
            </div>
            <div class="suggestion" data-prompt="What are the best practices for REST API design?">
              <strong>Best practices</strong> for REST API design
            </div>
            <div class="suggestion" data-prompt="Help me brainstorm a startup idea in the AI space">
              <strong>Brainstorm</strong> an AI startup idea
            </div>
          </div>
        </div>
      </div>
      <button class="scroll-bottom" id="scrollBottom">↓</button>
    </div>

    <div class="input-area">
      <div class="input-container" id="inputContainer">
        <div class="input-left">
          <button class="input-icon-btn" id="uploadBtn" title="Upload file">📎</button>
          <button class="input-icon-btn" id="micBtn" title="Voice input">🎤</button>
        </div>
        <textarea id="messageInput" placeholder="Message PCP Assistant..." rows="1"></textarea>
        <button class="send-btn" id="sendBtn" title="Send message">▲</button>
      </div>
      <input type="file" id="fileInput" multiple accept=".txt,.pdf,.docx,.jpg,.jpeg,.png" hidden/>
      <div class="input-footer">
        <span id="fileStatus"></span>
        <span id="charCount"></span>
      </div>
      <div class="image-bar" id="imageBar">
        <input type="text" id="imagePrompt" placeholder="Describe the image you want to create..."/>
        <button class="gen-btn" id="genImageBtn">🎨 Generate</button>
      </div>
    </div>
  </main>

  <!-- Settings Panel -->
  <div class="settings-overlay" id="settingsOverlay"></div>
  <div class="settings-panel" id="settingsPanel">
    <div class="settings-header">
      <h2>Settings</h2>
      <button class="settings-close" id="settingsClose">✕</button>
    </div>
    <div class="settings-section">
      <h3>Appearance</h3>
      <div class="setting-row">
        <label>Theme</label>
        <select id="settingTheme"><option value="dark">Dark</option><option value="light">Light</option></select>
      </div>
    </div>
    <div class="settings-section">
      <h3>AI Configuration</h3>
      <div class="setting-row">
        <label>System Prompt</label>
        <input type="text" id="settingPrompt" placeholder="Custom system prompt (leave blank for default)"/>
      </div>
    </div>
    <div class="settings-section">
      <h3>Speech</h3>
      <div class="setting-row">
        <label>TTS Voice</label>
        <select id="settingVoice"></select>
      </div>
      <div class="setting-row">
        <label>TTS Speed: <span id="speedValue">1.0</span></label>
        <input type="range" id="settingSpeed" min="0.5" max="2" step="0.1" value="1"/>
      </div>
    </div>
    <div class="settings-section">
      <h3>Data</h3>
      <div class="settings-btn-row">
        <button class="settings-btn" id="exportDataBtn">📤 Export Chats</button>
        <button class="settings-btn" id="importDataBtn">📥 Import Chats</button>
      </div>
      <input type="file" id="importFileInput" accept=".json" hidden/>
    </div>
    <div class="settings-section">
      <h3>Account</h3>
      <div class="settings-btn-row">
        <button class="settings-btn danger" id="deleteAccountBtn">🗑 Delete Account</button>
      </div>
    </div>
  </div>
</div>

<!-- Toast container -->
<div class="toast-container" id="toastContainer"></div>

<script>
/* ═══════════════════════════════════════════════════════════
   PCP Assistant — Client Application
   ═══════════════════════════════════════════════════════════ */

// ── State ────────────────────────────────────────────────
const CSRF = '__CSRF_TOKEN__';
let currentChatId = null;
let chats = {};            // id -> {title, updated}
let isStreaming = false;
let recognition = null;    // SpeechRecognition instance
let uploadedFileText = '';

// ── Helpers ──────────────────────────────────────────────
function $(id){ return document.getElementById(id) }
function esc(s){ return (s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;') }
async function api(url, opts={}){
  opts.headers = opts.headers || {};
  opts.headers['X-CSRF-Token'] = CSRF;
  if(opts.body && typeof opts.body === 'object' && !(opts.body instanceof FormData)){
    opts.headers['Content-Type'] = 'application/json';
    opts.body = JSON.stringify(opts.body);
  }
  return fetch(url, opts);
}
function toast(msg, type='info'){
  const c = $('toastContainer');
  const t = document.createElement('div');
  t.className = 'toast ' + type;
  t.textContent = msg;
  c.appendChild(t);
  setTimeout(()=>{t.style.animation='toastOut .3s ease forwards';setTimeout(()=>t.remove(),300)},3500);
}
function timeAgo(ts){
  if(!ts) return '';
  const d = new Date(ts);
  const now = new Date();
  const diff = (now - d) / 1000;
  if(diff < 86400 && d.getDate() === now.getDate()) return 'Today';
  if(diff < 172800) return 'Yesterday';
  if(diff < 604800) return d.toLocaleDateString(undefined,{weekday:'long'});
  return d.toLocaleDateString(undefined,{month:'short',day:'numeric'});
}
function formatTime(ts){
  if(!ts) return '';
  return new Date(ts).toLocaleTimeString(undefined,{hour:'2-digit',minute:'2-digit'});
}

// ── Markdown Setup ───────────────────────────────────────
marked.setOptions({
  highlight: function(code, lang){
    if(lang && hljs.getLanguage(lang)) return hljs.highlight(code,{language:lang}).value;
    return hljs.highlightAuto(code).value;
  },
  breaks: true
});
const defaultRenderer = new marked.Renderer();
const origCode = defaultRenderer.code;
defaultRenderer.code = function(code, lang, escaped){
  const l = lang ? esc(lang) : 'code';
  const highlighted = lang && hljs.getLanguage(lang)
    ? hljs.highlight(code,{language:lang}).value
    : esc(code);
  return `<pre><div class="code-header"><span>${l}</span><button class="copy-code-btn" onclick="copyCode(this)">Copy</button></div><code class="hljs">${highlighted}</code></pre>`;
};
marked.use({renderer: defaultRenderer});

function renderMd(text){
  return DOMPurify.sanitize(marked.parse(text || ''));
}

function copyCode(btn){
  const code = btn.closest('pre').querySelector('code').textContent;
  navigator.clipboard.writeText(code).then(()=>{btn.textContent='Copied!';setTimeout(()=>btn.textContent='Copy',1500)});
}

// ── Chat List ────────────────────────────────────────────
async function loadChats(){
  try{
    const r = await api('/api/chats');
    const data = await r.json();
    chats = {};
    data.forEach(c => chats[c.id] = {title:c.title, updated:c.updated_at});
    renderChatList();
  }catch(e){console.error('Failed to load chats',e)}
}

function renderChatList(filter=''){
  const list = $('chatList');
  list.innerHTML = '';
  const sorted = Object.entries(chats).sort((a,b)=> new Date(b[1].updated||0) - new Date(a[1].updated||0));
  let lastGroup = '';
  const lf = filter.toLowerCase();
  sorted.forEach(([id, c])=>{
    if(lf && !(c.title||'').toLowerCase().includes(lf)) return;
    const group = timeAgo(c.updated);
    if(group !== lastGroup){
      lastGroup = group;
      const gl = document.createElement('div');
      gl.className = 'chat-group-label';
      gl.textContent = group;
      list.appendChild(gl);
    }
    const item = document.createElement('div');
    item.className = 'chat-item' + (id===currentChatId?' active':'');
    item.innerHTML = `
      <span class="chat-icon">💬</span>
      <span class="chat-name">${esc(c.title||'New Chat')}</span>
      <button class="chat-dots" data-id="${id}">⋯</button>
      <div class="chat-menu" id="menu-${id}">
        <button onclick="renameChat('${id}')">✏️ Rename</button>
        <button onclick="exportChat('${id}')">📤 Export</button>
        <button class="danger" onclick="deleteChat('${id}')">🗑 Delete</button>
      </div>
    `;
    item.addEventListener('click', e=>{
      if(e.target.closest('.chat-dots')||e.target.closest('.chat-menu')) return;
      loadChat(id);
    });
    item.querySelector('.chat-dots').addEventListener('click', e=>{
      e.stopPropagation();
      closeAllMenus();
      document.getElementById('menu-'+id).classList.toggle('open');
    });
    list.appendChild(item);
  });
}

function closeAllMenus(){document.querySelectorAll('.chat-menu.open').forEach(m=>m.classList.remove('open'))}
document.addEventListener('click', closeAllMenus);

$('searchInput').addEventListener('input', e=> renderChatList(e.target.value));

// ── Chat Operations ──────────────────────────────────────
async function createNewChat(){
  try{
    const r = await api('/api/chat/new',{method:'POST',body:{}});
    const d = await r.json();
    if(d.id){
      chats[d.id] = {title:'New Chat', updated: new Date().toISOString()};
      currentChatId = d.id;
      $('chatTitleInput').value = 'New Chat';
      $('messagesWrap').innerHTML = '';
      showWelcome();
      renderChatList();
      $('messageInput').focus();
      closeMobileSidebar();
    }
  }catch(e){toast('Failed to create chat','error')}
}

async function loadChat(id){
  currentChatId = id;
  renderChatList();
  $('chatTitleInput').value = chats[id]?.title || 'Chat';
  $('messagesWrap').innerHTML = '';
  try{
    const r = await api('/api/chat/'+id);
    const msgs = await r.json();
    if(msgs.length === 0){
      showWelcome();
    } else {
      msgs.forEach(m=>{
        if(m.role==='system') return;
        appendMessage(m.role, m.content, m.timestamp, false);
      });
      scrollToBottom();
    }
  }catch(e){toast('Failed to load chat','error')}
  closeMobileSidebar();
}

async function renameChat(id){
  closeAllMenus();
  const newTitle = prompt('Rename chat:', chats[id]?.title||'Chat');
  if(newTitle===null) return;
  const title = newTitle.trim()||'Chat';
  try{
    await api('/api/chat/'+id+'/rename',{method:'PUT',body:{title}});
    chats[id].title = title;
    if(id===currentChatId) $('chatTitleInput').value = title;
    renderChatList();
    toast('Chat renamed','success');
  }catch(e){toast('Failed to rename','error')}
}

async function deleteChat(id){
  closeAllMenus();
  if(!confirm('Delete this conversation?')) return;
  try{
    await api('/api/chat/'+id,{method:'DELETE'});
    delete chats[id];
    if(id===currentChatId){
      const remaining = Object.keys(chats);
      if(remaining.length) loadChat(remaining[0]);
      else createNewChat();
    } else renderChatList();
    toast('Chat deleted','success');
  }catch(e){toast('Failed to delete','error')}
}

async function exportChat(id){
  closeAllMenus();
  try{
    const r = await api('/api/chat/'+id+'/export');
    const data = await r.json();
    const blob = new Blob([JSON.stringify(data,null,2)],{type:'application/json'});
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `pcp_chat_${(chats[id]?.title||'export').replace(/[^a-z0-9]/gi,'_')}.json`;
    a.click();
    URL.revokeObjectURL(url);
    toast('Chat exported','success');
  }catch(e){toast('Export failed','error')}
}

// ── Message Rendering ────────────────────────────────────
function showWelcome(){
  $('messagesWrap').innerHTML = `
    <div class="welcome" id="welcome">
      <h2>Hello! I'm PCP Assistant</h2>
      <p>How can I help you today?</p>
      <div class="suggestions">
        <div class="suggestion" data-prompt="Explain quantum computing in simple terms"><strong>Explain</strong> quantum computing simply</div>
        <div class="suggestion" data-prompt="Write a Python function for merge sort"><strong>Write code</strong> for merge sort in Python</div>
        <div class="suggestion" data-prompt="What are the best practices for REST API design?"><strong>Best practices</strong> for REST API design</div>
        <div class="suggestion" data-prompt="Help me brainstorm a startup idea in the AI space"><strong>Brainstorm</strong> an AI startup idea</div>
      </div>
    </div>`;
  document.querySelectorAll('.suggestion').forEach(s=>s.addEventListener('click',()=>{
    $('messageInput').value = s.dataset.prompt;
    autoResize($('messageInput'));
    updateSendBtn();
    $('messageInput').focus();
  }));
}

function appendMessage(role, content, timestamp, animate=true){
  const welcome = document.getElementById('welcome');
  if(welcome) welcome.remove();

  const div = document.createElement('div');
  div.className = 'message ' + role;
  if(animate) div.style.animationDelay = '0s';

  const avatar = role==='user' ? (window._userInitial||'U') : '✦';
  const rendered = role==='assistant' ? renderMd(content) : esc(content).replace(/\n/g,'<br>');

  div.innerHTML = `
    <div class="msg-avatar">${avatar}</div>
    <div class="msg-content">
      <div class="msg-bubble">${rendered}</div>
      <div class="msg-actions">
        <button class="msg-action-btn" onclick="copyMsg(this)">📋 Copy</button>
        ${role==='assistant' ? '<button class="msg-action-btn" onclick="speakMsg(this)">🔊 Speak</button>' : ''}
        ${role==='assistant' ? '<button class="msg-action-btn" onclick="regenerateMsg()">🔄 Regenerate</button>' : ''}
        ${role==='user' ? '<button class="msg-action-btn" onclick="editMsg(this)">✏️ Edit</button>' : ''}
      </div>
      <div class="msg-time">${timestamp ? formatTime(timestamp) : formatTime(new Date().toISOString())}</div>
    </div>
  `;
  $('messagesWrap').appendChild(div);
}

function copyMsg(btn){
  const text = btn.closest('.msg-content').querySelector('.msg-bubble').innerText;
  navigator.clipboard.writeText(text).then(()=>{btn.textContent='📋 Copied!';setTimeout(()=>btn.textContent='📋 Copy',1500)});
}

function speakMsg(btn){
  const text = btn.closest('.msg-content').querySelector('.msg-bubble').innerText;
  if(window.speechSynthesis.speaking){window.speechSynthesis.cancel();btn.textContent='🔊 Speak';return}
  const u = new SpeechSynthesisUtterance(text);
  const voiceName = $('settingVoice')?.value;
  if(voiceName){const v = speechSynthesis.getVoices().find(v=>v.name===voiceName);if(v) u.voice=v}
  u.rate = parseFloat($('settingSpeed')?.value||1);
  u.onend = ()=> btn.textContent='🔊 Speak';
  btn.textContent='⏹ Stop';
  speechSynthesis.speak(u);
}

function editMsg(btn){
  const bubble = btn.closest('.msg-content').querySelector('.msg-bubble');
  const text = bubble.innerText;
  $('messageInput').value = text;
  autoResize($('messageInput'));
  updateSendBtn();
  $('messageInput').focus();
}

async function regenerateMsg(){
  if(isStreaming || !currentChatId) return;
  // Get last user message and resend
  const msgs = $('messagesWrap').querySelectorAll('.message.user');
  if(!msgs.length) return;
  const lastUser = msgs[msgs.length-1].querySelector('.msg-bubble').innerText;
  // Remove last AI message
  const aiMsgs = $('messagesWrap').querySelectorAll('.message.assistant');
  if(aiMsgs.length) aiMsgs[aiMsgs.length-1].remove();
  // Resend
  await sendToAI(lastUser, true);
}

// ── Streaming ────────────────────────────────────────────
async function sendMessage(){
  const input = $('messageInput');
  let text = input.value.trim();
  if(!text || isStreaming) return;
  if(!currentChatId) await createNewChat();

  // Prepend uploaded file text if any
  if(uploadedFileText){
    text = `[Attached file content]:\n${uploadedFileText}\n\n[User question]:\n${text}`;
    uploadedFileText = '';
    $('fileStatus').textContent = '';
    $('fileInput').value = '';
  }

  input.value = '';
  autoResize(input);
  updateSendBtn();
  appendMessage('user', text);
  scrollToBottom();
  await sendToAI(text, false);
}

async function sendToAI(text, isRegenerate){
  isStreaming = true;
  $('sendBtn').classList.remove('active');

  // Create AI message placeholder
  const welcome = document.getElementById('welcome');
  if(welcome) welcome.remove();

  const div = document.createElement('div');
  div.className = 'message assistant';
  div.innerHTML = `
    <div class="msg-avatar">✦</div>
    <div class="msg-content">
      <div class="msg-bubble"><div class="typing-indicator"><div class="typing-dot"></div><div class="typing-dot"></div><div class="typing-dot"></div></div></div>
      <div class="msg-actions" style="opacity:0">
        <button class="msg-action-btn" onclick="copyMsg(this)">📋 Copy</button>
        <button class="msg-action-btn" onclick="speakMsg(this)">🔊 Speak</button>
        <button class="msg-action-btn" onclick="regenerateMsg()">🔄 Regenerate</button>
      </div>
      <div class="msg-time"></div>
    </div>
  `;
  $('messagesWrap').appendChild(div);
  scrollToBottom();

  const bubble = div.querySelector('.msg-bubble');
  let fullText = '';

  try{
    const endpoint = isRegenerate
      ? '/api/chat/'+currentChatId+'/regenerate'
      : '/api/chat/'+currentChatId+'/message';
    const r = await fetch(endpoint, {
      method:'POST',
      headers:{'Content-Type':'application/json','X-CSRF-Token':CSRF},
      body: JSON.stringify({message: text})
    });

    const reader = r.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while(true){
      const {value, done} = await reader.read();
      if(done) break;
      buffer += decoder.decode(value, {stream:true});
      const lines = buffer.split('\n');
      buffer = lines.pop() || '';
      for(const line of lines){
        if(!line.startsWith('data: ')) continue;
        const raw = line.slice(6).trim();
        if(!raw) continue;
        try{
          const data = JSON.parse(raw);
          if(data.done){
            // Final
            break;
          }
          if(data.error){
            fullText += '\n\n**Error:** ' + data.error;
            break;
          }
          if(data.content){
            fullText += data.content;
            bubble.innerHTML = renderMd(fullText) + '<span class="stream-cursor"></span>';
            scrollToBottom();
          }
        }catch(e){}
      }
    }

    // Final render
    bubble.innerHTML = renderMd(fullText);
    div.querySelector('.msg-time').textContent = formatTime(new Date().toISOString());

    // Auto-title on first message
    if(chats[currentChatId]?.title === 'New Chat' && fullText){
      const autoTitle = fullText.split(/[\n.!?]/)[0].slice(0,50).trim() || 'Chat';
      // Use first user message instead for better titles
      const userMsgs = $('messagesWrap').querySelectorAll('.message.user .msg-bubble');
      if(userMsgs.length){
        const t = userMsgs[0].innerText.slice(0,50).trim();
        if(t){
          chats[currentChatId].title = t;
          $('chatTitleInput').value = t;
          api('/api/chat/'+currentChatId+'/rename',{method:'PUT',body:{title:t}});
          renderChatList();
        }
      }
    }
  }catch(e){
    bubble.innerHTML = renderMd('**Network error.** Please check your connection and try again.');
    console.error(e);
  }

  isStreaming = false;
  updateSendBtn();
}

// ── Scroll ───────────────────────────────────────────────
function scrollToBottom(){
  const area = $('messagesArea');
  area.scrollTop = area.scrollHeight;
}

$('messagesArea').addEventListener('scroll', ()=>{
  const area = $('messagesArea');
  const atBottom = area.scrollHeight - area.scrollTop - area.clientHeight < 100;
  $('scrollBottom').classList.toggle('visible', !atBottom);
});
$('scrollBottom').addEventListener('click', scrollToBottom);

// ── Input ────────────────────────────────────────────────
function autoResize(el){
  el.style.height = 'auto';
  el.style.height = Math.min(el.scrollHeight, 180) + 'px';
}

function updateSendBtn(){
  const hasText = $('messageInput').value.trim().length > 0;
  $('sendBtn').classList.toggle('active', hasText && !isStreaming);
}

$('messageInput').addEventListener('input', function(){
  autoResize(this);
  updateSendBtn();
  const len = this.value.length;
  $('charCount').textContent = len > 0 ? len + ' chars' : '';
});
$('messageInput').addEventListener('keydown', e=>{
  if(e.key==='Enter' && !e.shiftKey){e.preventDefault();sendMessage()}
});
$('sendBtn').addEventListener('click', sendMessage);

// ── Chat Title ───────────────────────────────────────────
$('chatTitleInput').addEventListener('keydown', async e=>{
  if(e.key==='Enter'&&currentChatId){
    e.preventDefault();
    const t=$('chatTitleInput').value.trim()||'Chat';
    chats[currentChatId].title=t;
    await api('/api/chat/'+currentChatId+'/rename',{method:'PUT',body:{title:t}});
    renderChatList();
    $('chatTitleInput').blur();
  }
});

// ── Sidebar ──────────────────────────────────────────────
$('newChatBtn').addEventListener('click', createNewChat);
$('collapseBtn').addEventListener('click', ()=>{
  $('sidebar').classList.toggle('collapsed');
  $('collapseBtn').textContent = $('sidebar').classList.contains('collapsed') ? '▶' : '◀';
});
$('menuToggle').addEventListener('click', ()=>{
  $('sidebar').classList.add('mobile-open');
  $('sidebarOverlay').classList.add('mobile-open');
});
function closeMobileSidebar(){
  $('sidebar').classList.remove('mobile-open');
  $('sidebarOverlay').classList.remove('mobile-open');
}
$('sidebarOverlay').addEventListener('click', closeMobileSidebar);

$('logoutBtn').addEventListener('click', ()=>{
  if(confirm('Are you sure you want to logout?')) window.location.href='/logout';
});

// ── Theme ────────────────────────────────────────────────
function setTheme(theme){
  document.documentElement.setAttribute('data-theme', theme);
  $('themeToggle').textContent = theme==='dark' ? '🌙' : '☀️';
  localStorage.setItem('pcp-theme', theme);
  if($('settingTheme')) $('settingTheme').value = theme;
}

$('themeToggle').addEventListener('click', ()=>{
  const current = document.documentElement.getAttribute('data-theme');
  setTheme(current==='dark'?'light':'dark');
  api('/api/settings',{method:'PUT',body:{theme:current==='dark'?'light':'dark'}});
});

// ── Settings ─────────────────────────────────────────────
function openSettings(){
  $('settingsPanel').classList.add('open');
  $('settingsOverlay').classList.add('open');
  loadSettings();
}
function closeSettings(){
  $('settingsPanel').classList.remove('open');
  $('settingsOverlay').classList.remove('open');
}
$('settingsBtn').addEventListener('click', openSettings);
$('settingsClose').addEventListener('click', closeSettings);
$('settingsOverlay').addEventListener('click', closeSettings);

async function loadSettings(){
  try{
    const r = await api('/api/settings');
    const s = await r.json();
    if(s.theme) $('settingTheme').value = s.theme;
    if(s.system_prompt) $('settingPrompt').value = s.system_prompt;
    if(s.tts_speed != null){ $('settingSpeed').value = s.tts_speed; $('speedValue').textContent = s.tts_speed }

    // Update model badge
    $('modelBadge').textContent = 'AI';
  }catch(e){console.error('Settings load failed',e)}
}

function saveSettings(){
  const data = {
    theme: $('settingTheme').value,
    system_prompt: $('settingPrompt').value,
    tts_speed: parseFloat($('settingSpeed').value),
    tts_voice: $('settingVoice').value
  };
  api('/api/settings',{method:'PUT',body:data});
  setTheme(data.theme);
  $('modelBadge').textContent = 'AI';
}

$('settingTheme').addEventListener('change', saveSettings);
$('settingSpeed').addEventListener('input', function(){$('speedValue').textContent=this.value;saveSettings()});
$('settingPrompt').addEventListener('change', saveSettings);
$('settingVoice').addEventListener('change', saveSettings);

// Populate TTS voices
function loadVoices(){
  const voices = speechSynthesis.getVoices();
  const sel = $('settingVoice');
  sel.innerHTML = '<option value="">Default</option>';
  voices.forEach(v=>{
    const opt = document.createElement('option');
    opt.value = v.name;
    opt.textContent = v.name + (v.lang ? ' ('+v.lang+')' : '');
    sel.appendChild(opt);
  });
}
speechSynthesis.onvoiceschanged = loadVoices;
loadVoices();

// Export / Import
$('exportDataBtn').addEventListener('click', async ()=>{
  try{
    const r = await api('/api/export-all');
    const data = await r.json();
    const blob = new Blob([JSON.stringify(data,null,2)],{type:'application/json'});
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href=url;a.download='pcp_assistant_export.json';a.click();
    URL.revokeObjectURL(url);
    toast('Data exported','success');
  }catch(e){toast('Export failed','error')}
});

$('importDataBtn').addEventListener('click', ()=> $('importFileInput').click());
$('importFileInput').addEventListener('change', async function(){
  const file = this.files[0];
  if(!file) return;
  try{
    const text = await file.text();
    const data = JSON.parse(text);
    await api('/api/import-chats',{method:'POST',body:data});
    await loadChats();
    toast('Data imported','success');
  }catch(e){toast('Import failed','error')}
  this.value='';
});

$('deleteAccountBtn').addEventListener('click', async ()=>{
  if(!confirm('DELETE YOUR ACCOUNT? This cannot be undone!')) return;
  if(!confirm('Are you absolutely sure? All data will be permanently lost.')) return;
  try{
    await api('/api/account',{method:'DELETE'});
    window.location.href='/login';
  }catch(e){toast('Failed to delete account','error')}
});

// ── Speech-to-Text ───────────────────────────────────────
$('micBtn').addEventListener('click', ()=>{
  if(!('webkitSpeechRecognition' in window || 'SpeechRecognition' in window)){
    toast('Speech recognition not supported in this browser','error');
    return;
  }
  if(recognition){
    recognition.stop();
    recognition = null;
    $('micBtn').classList.remove('recording');
    return;
  }
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  recognition = new SR();
  recognition.continuous = true;
  recognition.interimResults = true;
  recognition.lang = 'en-US';
  $('micBtn').classList.add('recording');
  let finalTranscript = $('messageInput').value;
  recognition.onresult = e=>{
    let interim = '';
    for(let i=e.resultIndex;i<e.results.length;i++){
      if(e.results[i].isFinal) finalTranscript += e.results[i][0].transcript;
      else interim += e.results[i][0].transcript;
    }
    $('messageInput').value = finalTranscript + interim;
    autoResize($('messageInput'));
    updateSendBtn();
  };
  recognition.onerror = ()=>{recognition=null;$('micBtn').classList.remove('recording')};
  recognition.onend = ()=>{recognition=null;$('micBtn').classList.remove('recording')};
  recognition.start();
});

// ── File Upload ──────────────────────────────────────────
$('uploadBtn').addEventListener('click', ()=> $('fileInput').click());
$('fileInput').addEventListener('change', async function(){
  const files = this.files;
  if(!files.length) return;
  $('fileStatus').textContent = 'Extracting text...';
  uploadedFileText = '';

  for(const file of files){
    const ext = file.name.split('.').pop().toLowerCase();
    try{
      if(ext === 'txt'){
        uploadedFileText += await file.text() + '\n';
      } else if(ext === 'pdf'){
        const pdfjsLib = window['pdfjs-dist/build/pdf'];
        pdfjsLib.GlobalWorkerOptions.workerSrc = 'https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.246/pdf.worker.min.js';
        const ab = await file.arrayBuffer();
        const pdf = await pdfjsLib.getDocument({data:ab}).promise;
        for(let i=1;i<=pdf.numPages;i++){
          const page = await pdf.getPage(i);
          const tc = await page.getTextContent();
          uploadedFileText += tc.items.map(x=>x.str).join(' ')+'\n';
        }
      } else if(ext === 'docx'){
        const ab = await file.arrayBuffer();
        const result = await mammoth.extractRawText({arrayBuffer:ab});
        uploadedFileText += result.value + '\n';
      } else {
        uploadedFileText += '[Unsupported file: '+file.name+']\n';
      }
    }catch(e){
      uploadedFileText += '[Error reading '+file.name+']\n';
    }
  }
  const count = files.length;
  $('fileStatus').textContent = count + ' file(s) ready — text will be included with your next message';
  toast(count+' file(s) processed','success');
});

// ── Image Generation ─────────────────────────────────────
$('imageToggle').addEventListener('click', ()=>{
  $('imageBar').classList.toggle('open');
});

$('genImageBtn').addEventListener('click', async ()=>{
  const prompt = $('imagePrompt').value.trim();
  if(!prompt){toast('Enter an image description','error');return}
  const btn = $('genImageBtn');
  const orig = btn.innerHTML;
  btn.innerHTML = '⏳ Generating...';
  btn.disabled = true;
  try{
    const r = await api('/api/image/generate',{method:'POST',body:{prompt,model:'flux'}});
    const d = await r.json();
    if(d.success){
      const welcome = document.getElementById('welcome');
      if(welcome) welcome.remove();
      const div = document.createElement('div');
      div.className = 'message assistant';
      div.innerHTML = `
        <div class="msg-avatar">🎨</div>
        <div class="msg-content">
          <div class="msg-bubble">
            <img src="${d.image_url}" alt="Generated: ${esc(prompt)}" style="max-width:100%;border-radius:8px"/>
            <p style="margin-top:8px;font-size:12px;color:var(--text-muted)">Prompt: ${esc(prompt)}</p>
          </div>
          <div class="msg-actions">
            <button class="msg-action-btn" onclick="downloadImage('${d.image_url}','${prompt.replace(/[^a-z0-9]/gi,'_').slice(0,30)}')">💾 Download</button>
          </div>
        </div>`;
      $('messagesWrap').appendChild(div);
      scrollToBottom();
      $('imagePrompt').value = '';
      toast('Image generated!','success');
    } else {
      toast(d.error||'Generation failed','error');
    }
  }catch(e){toast('Network error','error')}
  btn.innerHTML = orig;
  btn.disabled = false;
});

$('imagePrompt').addEventListener('keydown',e=>{if(e.key==='Enter'){e.preventDefault();$('genImageBtn').click()}});

function downloadImage(url, name){
  const a = document.createElement('a');
  a.href=url;a.download='pcp_'+name+'_'+Date.now()+'.png';a.click();
}

// ── User Info ────────────────────────────────────────────
async function loadUserInfo(){
  try{
    const r = await api('/api/user');
    const u = await r.json();
    $('userName').textContent = u.username || 'User';
    $('userEmail').textContent = u.email || '';
    const initial = (u.username||'U')[0].toUpperCase();
    $('userAvatar').textContent = initial;
    window._userInitial = initial;
  }catch(e){console.error('User info failed',e)}
}

// ── Suggestion clicks ────────────────────────────────────
document.querySelectorAll('.suggestion').forEach(s=>s.addEventListener('click',()=>{
  $('messageInput').value = s.dataset.prompt;
  autoResize($('messageInput'));
  updateSendBtn();
  $('messageInput').focus();
}));

// ── Init ─────────────────────────────────────────────────
(async function init(){
  // Load theme
  const savedTheme = localStorage.getItem('pcp-theme') || 'dark';
  setTheme(savedTheme);

  await loadUserInfo();
  await loadChats();

  const ids = Object.keys(chats);
  if(ids.length) {
    const sorted = ids.sort((a,b)=> new Date(chats[b].updated||0) - new Date(chats[a].updated||0));
    await loadChat(sorted[0]);
  } else {
    await createNewChat();
  }

  // Load settings for model badge
  loadSettings();
})();
</script>
</body>
</html>"""

# ═══════════════════════════════════════════════════════════════
#  AUTHENTICATION ROUTES
# ═══════════════════════════════════════════════════════════════

@app.route("/")
def root():
    if "user_id" in session:
        return redirect("/chat")
    return redirect("/login")


@app.route("/login", methods=["GET"])
def login_page():
    if "user_id" in session:
        return redirect("/chat")
    google_display = "display:none" if not Config.GOOGLE_CLIENT_ID else ""
    html = AUTH_PAGE.replace("__CSRF_TOKEN__", session.get("csrf_token", ""))
    html = html.replace("__GOOGLE_CLIENT_ID__", Config.GOOGLE_CLIENT_ID)
    html = html.replace("__GOOGLE_DISPLAY__", google_display)
    return html


@app.route("/login", methods=["POST"])
def login_api():
    ip = request.remote_addr or "unknown"
    if not _check_rate_limit(ip):
        return jsonify({"success": False, "error": "Too many attempts. Try again in 5 minutes."}), 429

    data = request.get_json() or {}
    email = data.get("email", "").strip().lower()
    password = data.get("password", "").strip()
    remember = data.get("remember_me", False)

    if not email or not password:
        return jsonify({"success": False, "error": "Email and password are required"}), 400

    db = get_db()
    user = db.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()

    if not user or not check_password(password, user["password_hash"]):
        _record_attempt(ip)
        return jsonify({"success": False, "error": "Invalid email or password"}), 401

    _clear_attempts(ip)
    session["user_id"] = user["id"]
    session["username"] = user["username"]
    session["email"] = user["email"]
    session.permanent = bool(remember)

    return jsonify({
        "success": True,
        "user": {"id": user["id"], "username": user["username"], "email": user["email"]},
    })


@app.route("/register", methods=["POST"])
def register_api():
    data = request.get_json() or {}
    username = data.get("username", "").strip()
    email = data.get("email", "").strip().lower()
    password = data.get("password", "").strip()

    if not all([username, email, password]):
        return jsonify({"success": False, "error": "All fields are required"}), 400
    if len(password) < 6:
        return jsonify({"success": False, "error": "Password must be at least 6 characters"}), 400
    if len(username) < 3:
        return jsonify({"success": False, "error": "Username must be at least 3 characters"}), 400

    db = get_db()
    if db.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone():
        return jsonify({"success": False, "error": "Email already registered"}), 400
    if db.execute("SELECT id FROM users WHERE username = ?", (username,)).fetchone():
        return jsonify({"success": False, "error": "Username already taken"}), 400

    user_id = uuid.uuid4().hex
    pw_hash = hash_password(password)
    db.execute(
        "INSERT INTO users (id, username, email, password_hash) VALUES (?, ?, ?, ?)",
        (user_id, username, email, pw_hash),
    )
    # Create default settings
    db.execute("INSERT INTO settings (user_id) VALUES (?)", (user_id,))
    db.commit()

    session["user_id"] = user_id
    session["username"] = username
    session["email"] = email
    session.permanent = True
    log.info("New user registered: %s", email)

    return jsonify({
        "success": True,
        "user": {"id": user_id, "username": username, "email": email},
    })


@app.route("/logout")
def logout():
    session.clear()
    return redirect("/login")


@app.route("/auth/google", methods=["POST"])
def google_auth():
    """Handle Google OAuth ID token verification."""
    if not Config.GOOGLE_CLIENT_ID:
        return jsonify({"success": False, "error": "Google login not configured"}), 400

    token = (request.get_json() or {}).get("credential", "")
    if not token:
        return jsonify({"success": False, "error": "Missing credential"}), 400

    # Verify token with Google
    try:
        resp = requests.get(
            f"https://oauth2.googleapis.com/tokeninfo?id_token={token}", timeout=10
        )
        if resp.status_code != 200:
            return jsonify({"success": False, "error": "Invalid Google token"}), 401
        info = resp.json()
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 500

    email = info.get("email", "").lower()
    name = info.get("name", email.split("@")[0])
    google_id = info.get("sub", "")

    if not email:
        return jsonify({"success": False, "error": "No email in Google token"}), 400

    db = get_db()
    user = db.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()

    if user:
        # Existing user — log in
        user_id = user["id"]
    else:
        # New user — create account
        user_id = uuid.uuid4().hex
        db.execute(
            "INSERT INTO users (id, username, email, password_hash, google_id) VALUES (?, ?, ?, ?, ?)",
            (user_id, name, email, "google-oauth", google_id),
        )
        db.execute("INSERT INTO settings (user_id) VALUES (?)", (user_id,))
        db.commit()

    session["user_id"] = user_id
    session["username"] = name
    session["email"] = email
    session.permanent = True

    return jsonify({"success": True, "user": {"id": user_id, "username": name, "email": email}})

# ═══════════════════════════════════════════════════════════════
#  MAIN CHAT PAGE
# ═══════════════════════════════════════════════════════════════

@app.route("/chat")
@login_required
def chat_page():
    html = MAIN_PAGE.replace("__CSRF_TOKEN__", session.get("csrf_token", ""))
    return html

# ═══════════════════════════════════════════════════════════════
#  CHAT API
# ═══════════════════════════════════════════════════════════════

@app.route("/api/chat/new", methods=["POST"])
@login_required
def api_new_chat():
    user_id = session["user_id"]
    chat_id = uuid.uuid4().hex
    db = get_db()
    db.execute(
        "INSERT INTO chats (id, user_id, title) VALUES (?, ?, ?)",
        (chat_id, user_id, "New Chat"),
    )
    # Insert system prompt as first message
    db.execute(
        "INSERT INTO messages (chat_id, role, content) VALUES (?, ?, ?)",
        (chat_id, "system", DEFAULT_SYSTEM_PROMPT),
    )
    db.commit()
    return jsonify({"id": chat_id})


@app.route("/api/chats", methods=["GET"])
@login_required
def api_list_chats():
    user_id = session["user_id"]
    db = get_db()
    rows = db.execute(
        "SELECT id, title, updated_at FROM chats WHERE user_id = ? ORDER BY updated_at DESC",
        (user_id,),
    ).fetchall()
    return jsonify([{"id": r["id"], "title": r["title"], "updated_at": r["updated_at"]} for r in rows])


@app.route("/api/chat/<chat_id>", methods=["GET"])
@login_required
def api_get_chat(chat_id):
    user_id = session["user_id"]
    db = get_db()
    # Verify ownership
    chat = db.execute("SELECT id FROM chats WHERE id = ? AND user_id = ?", (chat_id, user_id)).fetchone()
    if not chat:
        return jsonify([])

    rows = db.execute(
        "SELECT role, content, timestamp FROM messages WHERE chat_id = ? ORDER BY timestamp",
        (chat_id,),
    ).fetchall()
    return jsonify([{"role": r["role"], "content": r["content"], "timestamp": r["timestamp"]} for r in rows if r["role"] != "system"])


@app.route("/api/chat/<chat_id>/message", methods=["POST"])
@login_required
def api_send_message(chat_id):
    user_id = session["user_id"]
    data = request.get_json() or {}
    user_message = data.get("message", "").strip()

    if not user_message:
        return jsonify({"error": "Empty message"}), 400
    if not Config.OPENROUTER_API_KEY:
        return jsonify({"error": "OpenRouter API key not configured. Add it to .env file."}), 400

    db = get_db()
    chat = db.execute("SELECT id FROM chats WHERE id = ? AND user_id = ?", (chat_id, user_id)).fetchone()
    if not chat:
        return jsonify({"error": "Chat not found"}), 404

    # Save user message
    db.execute("INSERT INTO messages (chat_id, role, content) VALUES (?, ?, ?)", (chat_id, "user", user_message))
    db.commit()

    # Build conversation history
    rows = db.execute(
        "SELECT role, content FROM messages WHERE chat_id = ? ORDER BY timestamp", (chat_id,)
    ).fetchall()
    messages = [{"role": r["role"], "content": r["content"]} for r in rows]

    # Ensure system prompt exists
    if not messages or messages[0]["role"] != "system":
        messages.insert(0, {"role": "system", "content": DEFAULT_SYSTEM_PROMPT})

    # Get user settings
    settings = db.execute("SELECT * FROM settings WHERE user_id = ?", (user_id,)).fetchone()
    model = settings["model"] if settings else Config.DEFAULT_MODEL
    temperature = settings["temperature"] if settings else 0.7
    max_tokens = settings["max_tokens"] if settings else 2048

    # Override system prompt if user has custom one
    if settings and settings["system_prompt"]:
        messages[0] = {"role": "system", "content": settings["system_prompt"]}

    provider = get_provider()

    def generate():
        full_response = []
        try:
            for chunk in provider.chat_stream(messages, model=model, temperature=temperature, max_tokens=max_tokens):
                full_response.append(chunk)
                yield f"data: {json.dumps({'content': chunk})}\n\n"

            # Save complete response
            complete = "".join(full_response)
            if complete:
                save_db = sqlite3.connect(Config.DATABASE)
                save_db.execute(
                    "INSERT INTO messages (chat_id, role, content) VALUES (?, ?, ?)",
                    (chat_id, "assistant", complete),
                )
                save_db.execute("UPDATE chats SET updated_at = CURRENT_TIMESTAMP WHERE id = ?", (chat_id,))
                save_db.commit()
                save_db.close()

            yield f"data: {json.dumps({'done': True})}\n\n"
        except Exception as exc:
            log.error("Streaming error: %s", exc)
            yield f"data: {json.dumps({'error': str(exc)})}\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/api/chat/<chat_id>/regenerate", methods=["POST"])
@login_required
def api_regenerate(chat_id):
    """Regenerate the last AI response — deletes last assistant msg and re-streams."""
    user_id = session["user_id"]
    db = get_db()
    chat = db.execute("SELECT id FROM chats WHERE id = ? AND user_id = ?", (chat_id, user_id)).fetchone()
    if not chat:
        return jsonify({"error": "Chat not found"}), 404

    # Delete last assistant message
    last_ai = db.execute(
        "SELECT id FROM messages WHERE chat_id = ? AND role = 'assistant' ORDER BY timestamp DESC LIMIT 1",
        (chat_id,),
    ).fetchone()
    if last_ai:
        db.execute("DELETE FROM messages WHERE id = ?", (last_ai["id"],))
        db.commit()

    # Rebuild history and stream
    rows = db.execute("SELECT role, content FROM messages WHERE chat_id = ? ORDER BY timestamp", (chat_id,)).fetchall()
    messages = [{"role": r["role"], "content": r["content"]} for r in rows]
    if not messages or messages[0]["role"] != "system":
        messages.insert(0, {"role": "system", "content": DEFAULT_SYSTEM_PROMPT})

    settings = db.execute("SELECT * FROM settings WHERE user_id = ?", (user_id,)).fetchone()
    model = settings["model"] if settings else Config.DEFAULT_MODEL
    temperature = settings["temperature"] if settings else 0.7
    max_tokens = settings["max_tokens"] if settings else 2048

    if settings and settings["system_prompt"]:
        messages[0] = {"role": "system", "content": settings["system_prompt"]}

    provider = get_provider()

    def generate():
        full_response = []
        try:
            for chunk in provider.chat_stream(messages, model=model, temperature=temperature, max_tokens=max_tokens):
                full_response.append(chunk)
                yield f"data: {json.dumps({'content': chunk})}\n\n"
            complete = "".join(full_response)
            if complete:
                save_db = sqlite3.connect(Config.DATABASE)
                save_db.execute("INSERT INTO messages (chat_id, role, content) VALUES (?, ?, ?)", (chat_id, "assistant", complete))
                save_db.execute("UPDATE chats SET updated_at = CURRENT_TIMESTAMP WHERE id = ?", (chat_id,))
                save_db.commit()
                save_db.close()
            yield f"data: {json.dumps({'done': True})}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'error': str(exc)})}\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/api/chat/<chat_id>/rename", methods=["PUT"])
@login_required
def api_rename_chat(chat_id):
    user_id = session["user_id"]
    title = (request.get_json() or {}).get("title", "").strip() or "Chat"
    db = get_db()
    db.execute(
        "UPDATE chats SET title = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ? AND user_id = ?",
        (title, chat_id, user_id),
    )
    db.commit()
    return jsonify({"ok": True})


@app.route("/api/chat/<chat_id>", methods=["DELETE"])
@login_required
def api_delete_chat(chat_id):
    user_id = session["user_id"]
    db = get_db()
    # Messages cascade-delete via foreign key
    db.execute("DELETE FROM chats WHERE id = ? AND user_id = ?", (chat_id, user_id))
    db.commit()
    return "", 204


@app.route("/api/chat/<chat_id>/clear", methods=["DELETE"])
@login_required
def api_clear_chat(chat_id):
    user_id = session["user_id"]
    db = get_db()
    chat = db.execute("SELECT id FROM chats WHERE id = ? AND user_id = ?", (chat_id, user_id)).fetchone()
    if not chat:
        return jsonify({"error": "Not found"}), 404
    db.execute("DELETE FROM messages WHERE chat_id = ?", (chat_id,))
    db.execute("INSERT INTO messages (chat_id, role, content) VALUES (?, ?, ?)", (chat_id, "system", DEFAULT_SYSTEM_PROMPT))
    db.commit()
    return jsonify({"ok": True})


@app.route("/api/chat/<chat_id>/export", methods=["GET"])
@login_required
def api_export_chat(chat_id):
    user_id = session["user_id"]
    db = get_db()
    chat = db.execute("SELECT * FROM chats WHERE id = ? AND user_id = ?", (chat_id, user_id)).fetchone()
    if not chat:
        return jsonify({"error": "Not found"}), 404
    messages = db.execute(
        "SELECT role, content, timestamp FROM messages WHERE chat_id = ? ORDER BY timestamp", (chat_id,)
    ).fetchall()
    return jsonify({
        "title": chat["title"],
        "created_at": chat["created_at"],
        "messages": [{"role": m["role"], "content": m["content"], "timestamp": m["timestamp"]} for m in messages],
    })


@app.route("/api/import-chats", methods=["POST"])
@login_required
def api_import_chats():
    user_id = session["user_id"]
    data = request.get_json()
    db = get_db()

    if isinstance(data, dict) and "title" in data:
        # Single chat import
        data = [data]
    elif isinstance(data, dict) and "chats" in data:
        data = data["chats"]

    if not isinstance(data, list):
        return jsonify({"error": "Invalid format"}), 400

    for chat_data in data:
        chat_id = uuid.uuid4().hex
        title = chat_data.get("title", "Imported Chat")
        db.execute("INSERT INTO chats (id, user_id, title) VALUES (?, ?, ?)", (chat_id, user_id, title))
        for msg in chat_data.get("messages", []):
            db.execute(
                "INSERT INTO messages (chat_id, role, content) VALUES (?, ?, ?)",
                (chat_id, msg.get("role", "user"), msg.get("content", "")),
            )
    db.commit()
    return jsonify({"ok": True, "imported": len(data)})


@app.route("/api/export-all", methods=["GET"])
@login_required
def api_export_all():
    user_id = session["user_id"]
    db = get_db()
    chats_rows = db.execute("SELECT * FROM chats WHERE user_id = ? ORDER BY updated_at DESC", (user_id,)).fetchall()
    result = []
    for chat in chats_rows:
        msgs = db.execute(
            "SELECT role, content, timestamp FROM messages WHERE chat_id = ? ORDER BY timestamp", (chat["id"],)
        ).fetchall()
        result.append({
            "title": chat["title"],
            "created_at": chat["created_at"],
            "messages": [{"role": m["role"], "content": m["content"], "timestamp": m["timestamp"]} for m in msgs],
        })
    return jsonify({"chats": result, "exported_at": datetime.utcnow().isoformat()})

# ═══════════════════════════════════════════════════════════════
#  SETTINGS API
# ═══════════════════════════════════════════════════════════════

@app.route("/api/settings", methods=["GET"])
@login_required
def api_get_settings():
    user_id = session["user_id"]
    db = get_db()
    row = db.execute("SELECT * FROM settings WHERE user_id = ?", (user_id,)).fetchone()
    if not row:
        db.execute("INSERT INTO settings (user_id) VALUES (?)", (user_id,))
        db.commit()
        row = db.execute("SELECT * FROM settings WHERE user_id = ?", (user_id,)).fetchone()
    return jsonify({k: row[k] for k in row.keys()})


@app.route("/api/settings", methods=["PUT"])
@login_required
def api_update_settings():
    user_id = session["user_id"]
    data = request.get_json() or {}
    allowed = {"theme", "ai_provider", "model", "temperature", "max_tokens", "system_prompt", "tts_voice", "tts_speed"}
    updates = {k: v for k, v in data.items() if k in allowed}
    if not updates:
        return jsonify({"ok": True})

    db = get_db()
    # Ensure row exists
    if not db.execute("SELECT 1 FROM settings WHERE user_id = ?", (user_id,)).fetchone():
        db.execute("INSERT INTO settings (user_id) VALUES (?)", (user_id,))

    set_clause = ", ".join(f"{k} = ?" for k in updates)
    values = list(updates.values()) + [user_id]
    db.execute(f"UPDATE settings SET {set_clause} WHERE user_id = ?", values)
    db.commit()
    return jsonify({"ok": True})

# ═══════════════════════════════════════════════════════════════
#  USER API
# ═══════════════════════════════════════════════════════════════

@app.route("/api/user", methods=["GET"])
@login_required
def api_user_info():
    return jsonify({
        "username": session.get("username"),
        "email": session.get("email"),
    })


@app.route("/api/account", methods=["DELETE"])
@login_required
def api_delete_account():
    user_id = session["user_id"]
    db = get_db()
    # Cascading deletes handle chats, messages, settings
    db.execute("DELETE FROM users WHERE id = ?", (user_id,))
    db.commit()
    session.clear()
    return jsonify({"ok": True})

# ═══════════════════════════════════════════════════════════════
#  IMAGE API
# ═══════════════════════════════════════════════════════════════

@app.route("/api/image/generate", methods=["POST"])
@login_required
def api_generate_image():
    data = request.get_json() or {}
    prompt = data.get("prompt", "").strip()
    model = data.get("model", "flux")
    if not prompt:
        return jsonify({"success": False, "error": "Prompt is required"}), 400

    img_b64, error = generate_image(prompt, model)
    if img_b64:
        return jsonify({"success": True, "image_url": f"data:image/png;base64,{img_b64}", "prompt": prompt})
    return jsonify({"success": False, "error": error}), 500


@app.route("/api/image/models", methods=["GET"])
@login_required
def api_image_models():
    return jsonify({"models": list(_IMAGE_MODELS.keys())})

# ═══════════════════════════════════════════════════════════════
#  RUN
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print()
    print("=" * 55)
    print("  PCP Assistant - Starting Up")
    print("=" * 55)
    print(f"  Database    : {Config.DATABASE}")
    print(f"  OpenRouter  : {'[OK] Configured' if Config.OPENROUTER_API_KEY else '[!!] Not set (add to .env)'}")
    print(f"  HuggingFace : {'[OK] Configured' if Config.HUGGINGFACE_TOKEN else '[--] Not set (image gen disabled)'}")
    print(f"  Google OAuth: {'[OK] Configured' if Config.GOOGLE_CLIENT_ID else '[--] Not set (Google login disabled)'}")
    print(f"  Default Model: {Config.DEFAULT_MODEL}")
    print("=" * 55)
    print("  Open: http://localhost:8080")
    print("=" * 55)
    print()
    app.run(host="0.0.0.0", port=8080, debug=True)
