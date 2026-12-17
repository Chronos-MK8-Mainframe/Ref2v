"""Lightweight local WebUI server for Ref2v / sfumato tela."""

from __future__ import annotations

import atexit
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = Path(os.environ.get("TELA_OUTPUT_DIR") or (BASE_DIR / "outputs"))
CACHE_DIR = Path(os.environ.get("TELA_CACHE") or (Path.home() / ".cache" / "tela"))
SPILL_DIR = Path(os.environ.get("TELA_SPILL_DIR") or (CACHE_DIR / "spill"))
UPLOAD_DIR = CACHE_DIR / "webui_uploads"
WEBUI_DIR = BASE_DIR / "webui"
TELA_EXE = Path(os.environ.get("LOCALAPPDATA", "")) / "tela" / "bin" / "tela.exe"

TELA_HOST = "127.0.0.1"
TELA_PORT = 8765
TELA_BASE = f"http://{TELA_HOST}:{TELA_PORT}"
WEBUI_HOST = "127.0.0.1"
WEBUI_PORT = 7860

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SPILL_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__, static_folder=str(WEBUI_DIR), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 512 * 1024 * 1024  # 512 MiB upload limit

_tela_proc: subprocess.Popen | None = None
_saved_jobs: dict[str, str] = {}


def _tela_env() -> dict[str, str]:
    env = os.environ.copy()
    env["TELA_MODELS"] = str(BASE_DIR)
    env["TELA_OUTPUT_DIR"] = str(OUTPUT_DIR)
    env["TELA_VRAM_BUDGET"] = "4800mb"
    env["TELA_CACHE"] = str(CACHE_DIR)
    env["TELA_SPILL_DIR"] = str(SPILL_DIR)
    return env


def _http_json(method: str, path: str, payload: dict | None = None, timeout: int = 10) -> tuple[int, dict]:
    url = f"{TELA_BASE}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw)
        except json.JSONDecodeError:
            return exc.code, {"error": {"message": raw or str(exc)}}
    except Exception as exc:
        return 503, {"error": {"message": f"tela serve unavailable: {exc}"}}


def ensure_tela_serve() -> None:
    global _tela_proc
    status, _ = _http_json("GET", "/livez", timeout=2)
    if status == 200:
        return
    if _tela_proc is not None and _tela_proc.poll() is None:
        return
    if not TELA_EXE.exists():
        raise FileNotFoundError(f"tela.exe not found at {TELA_EXE}")
    cmd = [
        str(TELA_EXE),
        "serve",
        "--preset",
        "ref2v-4050-fast",
        "--listen",
        f"{TELA_HOST}:{TELA_PORT}",
        "--allow-local-paths",
    ]
    _tela_proc = subprocess.Popen(cmd, env=_tela_env(), cwd=str(BASE_DIR))


@atexit.register
def _cleanup() -> None:
    if _tela_proc is not None and _tela_proc.poll() is None:
        _tela_proc.terminate()
        try:
            _tela_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _tela_proc.kill()


def _list_saved_outputs() -> list[dict]:
    files = sorted(OUTPUT_DIR.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [
        {
            "name": p.name,
            "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
            "mtime": int(p.stat().st_mtime),
            "url": f"/api/outputs/{p.name}",
        }
        for p in files[:30]
    ]


def _save_upload(file_storage, suffix_fallback: str) -> Path:
    ext = Path(file_storage.filename or "").suffix.lower()
    if not ext or len(ext) > 10:
        ext = suffix_fallback
    dest = UPLOAD_DIR / f"{uuid.uuid4().hex}{ext}"
    file_storage.save(dest)
    return dest


@app.get("/")
def index():
    return send_from_directory(WEBUI_DIR, "index.html")


@app.get("/api/health")
def api_health():
    status, health = _http_json("GET", "/health", timeout=3)
    ready_code, ready = _http_json("GET", "/readyz", timeout=3)
    return jsonify(
        {
            "tela_up": status == 200,
            "ready": ready_code == 200,
            "health": health,
            "readyz": ready,
            "outputs": _list_saved_outputs(),
        }
    )


@app.post("/api/free")
def api_free():
    code, body = _http_json("POST", "/free", timeout=10)
    return jsonify(body), code


@app.get("/api/refmods")
def api_refmods():
    code, body = _http_json("GET", "/v1/refmods", timeout=5)
    return jsonify(body), code


@app.post("/api/generate")
def api_generate():
    prompt = (request.form.get("prompt") or "").strip()
    if not prompt:
        return jsonify({"error": {"message": "Prompt is required."}}), 400

    refs: list[str] = []
    for img_file in request.files.getlist("ref_images"):
        if img_file and img_file.filename:
            saved = _save_upload(img_file, ".png")
            refs.append(f"{saved}:0.92mp")

    guide_file = request.files.get("guide_video")
    if guide_file and guide_file.filename:
        saved = _save_upload(guide_file, ".mp4")
        refs.append(f"{saved}:0.23mp")

    audio_file = request.files.get("audio_file")
    if audio_file and audio_file.filename:
        saved = _save_upload(audio_file, ".wav")
        refs.append(str(saved))

    size = (request.form.get("size") or "1280x768").strip()
    frames = int(request.form.get("frames") or 243)
    steps = int(request.form.get("steps") or 4)
    seed = int(request.form.get("seed") or -1)
    audio_mode = (request.form.get("audio") or "generate").strip()
    spectral = (request.form.get("spectral") or "on").strip()
    ref_tokens = (request.form.get("ref_tokens") or "pcrg").strip()
    refmod = (request.form.get("refmod") or "").strip()

    if spectral.lower() in {"off", "false", "0"}:
        spectral_val: bool | str = False
    elif spectral.startswith("fixed:"):
        spectral_val = spectral
    elif steps <= 4:
        spectral_val = "fixed:0.50@0,0.60@1,0.75@2"
    else:
        spectral_val = True

    payload: dict = {
        "prompt": prompt,
        "size": size,
        "frames": frames,
        "steps": steps,
        "seed": seed,
        "audio": audio_mode,
        "spectral": spectral_val,
        "ref_tokens": ref_tokens,
    }
    if refs:
        payload["refs"] = refs
    if refmod and refmod != "none":
        payload["refmod"] = refmod

    code, body = _http_json("POST", "/v1/videos", payload=payload, timeout=20)
    return jsonify(body), code


@app.get("/api/videos/<job_id>")
def api_video_status(job_id: str):
    code, body = _http_json("GET", f"/v1/videos/{job_id}", timeout=5)
    if code == 200 and body.get("status") == "completed":
        if job_id not in _saved_jobs:
            stamp = time.strftime("%Y%m%d_%H%M%S")
            out_name = f"ref2v_{stamp}_{job_id}.mp4"
            out_path = OUTPUT_DIR / out_name
            try:
                with urllib.request.urlopen(f"{TELA_BASE}/v1/videos/{job_id}/content", timeout=60) as resp:
                    out_path.write_bytes(resp.read())
                _saved_jobs[job_id] = out_name
            except Exception as exc:
                body["save_warning"] = str(exc)
        if job_id in _saved_jobs:
            body["saved_file"] = _saved_jobs[job_id]
            body["output_url"] = f"/api/outputs/{_saved_jobs[job_id]}"
    return jsonify(body), code


@app.get("/api/outputs/<path:filename>")
def api_output_file(filename: str):
    return send_from_directory(OUTPUT_DIR, filename, conditional=True)


if __name__ == "__main__":
    ensure_tela_serve()
    print(f"Ref2v WebUI running at http://{WEBUI_HOST}:{WEBUI_PORT} (backend {TELA_BASE})")
    app.run(host=WEBUI_HOST, port=WEBUI_PORT, debug=False, threaded=True)
