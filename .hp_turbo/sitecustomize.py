import ast
import base64
import builtins
import concurrent.futures
import inspect
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import types

_HP_STAGE = os.environ.get("HP_STAGE", "").strip().upper()
_HP_LOCK = threading.Lock()
_HP_PREWARM_DONE = False
_HP_ELEVEN_TIER = os.environ.get("HP_ELEVEN_TIER", "").strip().lower()
_MEM_TTS_CACHE = {}

_RP_ENDPOINT_ID = os.environ.get("RUNPOD_ENDPOINT_ID", "").strip()
_RP_API_KEY = os.environ.get("RUNPOD_API_KEY", "").strip()
_USE_RUNPOD_QWEN = bool(_RP_ENDPOINT_ID and _RP_API_KEY)
_RP_TAKE_COUNTS = {}
_RP_STATS = {"calls": 0, "gpu_sec": 0.0, "retakes": 0}


def _find_system_chrome() -> str:
    env_c = os.environ.get("HP_SYSTEM_CHROME", "").strip()
    if env_c and os.path.exists(env_c):
        return env_c
    for cand in (
        "/usr/bin/google-chrome",
        "/usr/bin/google-chrome-stable",
    ):
        if os.path.exists(cand) and os.access(cand, os.X_OK):
            return cand
    return ""


# In PREPARE stage (Audio & Plan), stub playwright in sys.modules so ensure_env()
# passes in 0.0001s without installing Playwright or booting headless Chrome!
if _HP_STAGE == "PREPARE":
    if "playwright" not in sys.modules:
        _pw_pkg = types.ModuleType("playwright")
        _pw_sync = types.ModuleType("playwright.sync_api")

        class _DummyBrowser:
            def close(self):
                pass

        class _DummyBrowserType:
            name = "chromium"
            def launch(self, *args, **kwargs):
                return _DummyBrowser()

        class _DummyPlaywrightCtx:
            chromium = _DummyBrowserType()
            def start(self):
                return self
            def stop(self):
                pass
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass

        def _dummy_sync_playwright():
            return _DummyPlaywrightCtx()

        _pw_sync.sync_playwright = _dummy_sync_playwright
        _pw_pkg.sync_api = _pw_sync
        sys.modules["playwright"] = _pw_pkg
        sys.modules["playwright.sync_api"] = _pw_sync
else:
    def _patch_playwright():
        try:
            from playwright.sync_api._generated import BrowserType
        except Exception:
            return
        if getattr(BrowserType.launch, "_hp_patched", False):
            return
        orig_launch = BrowserType.launch

        def fast_launch(self, *args, **kwargs):
            chrome_bin = _find_system_chrome()
            if (
                chrome_bin
                and getattr(self, "name", "chromium") == "chromium"
                and "executable_path" not in kwargs
                and "channel" not in kwargs
            ):
                try:
                    kw = dict(kwargs)
                    extra_args = list(kw.get("args") or [])
                    if "--allow-file-access-from-files" not in extra_args:
                        extra_args.append("--allow-file-access-from-files")
                    kw["args"] = extra_args
                    return orig_launch(self, *args, executable_path=chrome_bin, **kw)
                except Exception:
                    pass
            return orig_launch(self, *args, **kwargs)

        fast_launch._hp_patched = True
        BrowserType.launch = fast_launch

    _orig_import = builtins.__import__
    def _hp_import(name, globals=None, locals=None, fromlist=(), level=0):
        mod = _orig_import(name, globals, locals, fromlist, level)
        if name == "playwright.sync_api" or name.startswith("playwright."):
            _patch_playwright()
        return mod
    builtins.__import__ = _hp_import


if _HP_STAGE == "PREPARE":
    try:
        import requests as _req_mod
        _tls_local = threading.local()
        _orig_req_get = _req_mod.get
        _orig_req_post = _req_mod.post
        _orig_req_delete = getattr(_req_mod, "delete", None)

        def _get_thread_session():
            sess = getattr(_tls_local, "session", None)
            if sess is None:
                if hasattr(_req_mod, "Session"):
                    sess = _req_mod.Session()
                    try:
                        from requests.adapters import HTTPAdapter
                        adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
                        sess.mount("https://", adapter)
                        sess.mount("http://", adapter)
                    except Exception:
                        pass
                _tls_local.session = sess
            return sess

        class _SyntheticResp:
            def __init__(self, status_code: int, json_data=None, content: bytes = b"", text: str = ""):
                self.status_code = status_code
                self._json = json_data
                if content:
                    self.content = content
                elif json_data is not None:
                    self.content = json.dumps(json_data, ensure_ascii=False).encode("utf-8")
                else:
                    self.content = text.encode("utf-8")
                self.text = text or (json.dumps(json_data, ensure_ascii=False) if json_data is not None else "")
                self.headers = {}

            def json(self):
                if self._json is not None:
                    return self._json
                return json.loads(self.content.decode("utf-8", "ignore"))

            def raise_for_status(self):
                if self.status_code >= 400:
                    raise RuntimeError(f"HTTP {self.status_code}: {self.text[:250]}")

        def _call_runpod_qwen_tts(text: str, take_idx: int) -> _SyntheticResp:
            sess = _get_thread_session()
            rp_headers = {
                "Authorization": f"Bearer {_RP_API_KEY}",
                "Content-Type": "application/json",
            }
            run_url = f"https://api.runpod.ai/v2/{_RP_ENDPOINT_ID}/run"
            payload = {
                "input": {
                    "mode": "tts",
                    "text": text,
                    "take_idx": int(take_idx),
                    "output_format": "mp3_44100_192",
                }
            }

            last_err = ""
            for attempt in range(3):
                try:
                    r_sub = sess.post(run_url, headers=rp_headers, json=payload, timeout=30) if sess is not None else _orig_req_post(run_url, headers=rp_headers, json=payload, timeout=30)
                    if r_sub.status_code >= 500 or r_sub.status_code == 429:
                        last_err = f"HTTP {r_sub.status_code}: {r_sub.text[:200]}"
                        time.sleep(1.5 * (attempt + 1))
                        continue
                    if r_sub.status_code != 200:
                        return _SyntheticResp(r_sub.status_code, text=f"RunPod submit error: {r_sub.text[:300]}")

                    sub_j = r_sub.json()
                    job_id = sub_j.get("id")
                    if not job_id:
                        last_err = f"No job_id: {sub_j}"
                        time.sleep(1.0)
                        continue

                    status_url = f"https://api.runpod.ai/v2/{_RP_ENDPOINT_ID}/status/{job_id}"
                    t_start = time.time()
                    poll_delay = 0.45
                    while (time.time() - t_start) < 280.0:
                        time.sleep(poll_delay)
                        poll_delay = min(1.3, poll_delay * 1.12)
                        r_st = sess.get(status_url, headers=rp_headers, timeout=30) if sess is not None else _orig_req_get(status_url, headers=rp_headers, timeout=30)
                        if r_st.status_code >= 500 or r_st.status_code == 429:
                            continue
                        if r_st.status_code != 200:
                            last_err = f"Status HTTP {r_st.status_code}: {r_st.text[:200]}"
                            break
                        st_j = r_st.json()
                        st = str(st_j.get("status", "")).upper()
                        if st == "COMPLETED":
                            out_obj = st_j.get("output") or {}
                            b64_aud = out_obj.get("audio_b64", "")
                            if not b64_aud:
                                last_err = f"Completed without audio_b64: {out_obj}"
                                break
                            raw_mp3 = base64.b64decode(b64_aud)
                            with _HP_LOCK:
                                _RP_STATS["calls"] += 1
                                _RP_STATS["gpu_sec"] += float(out_obj.get("gen_sec", 0.0) or 0.0)
                                if take_idx > 0:
                                    _RP_STATS["retakes"] += 1
                            return _SyntheticResp(200, content=raw_mp3)
                        if st in ("FAILED", "CANCELLED", "TIMED_OUT"):
                            last_err = f"RunPod job {st}: {st_j}"
                            break
                except Exception as exc:
                    last_err = str(exc)
                    time.sleep(1.2 * (attempt + 1))

            return _SyntheticResp(502, text=f"RunPod Qwen3-TTS failed after 3 attempts: {last_err[:300]}")

        def _hp_req_get(url, *args, **kwargs):
            global _HP_ELEVEN_TIER
            u_str = str(url)
            if _USE_RUNPOD_QWEN and "api.elevenlabs.io" in u_str:
                if "/user/subscription" in u_str:
                    _HP_ELEVEN_TIER = "qwen3_runpod"
                    return _SyntheticResp(200, {
                        "tier": "qwen3_runpod (RunPod GPU • Ru-Stress-CF)",
                        "character_limit": 99999999,
                        "character_count": 0,
                    })
                if "/voices" in u_str:
                    return _SyntheticResp(200, {
                        "voices": [{"voice_id": "qwen3_runpod_clone", "name": "Daniil_HP_Qwen3"}]
                    })
                return _SyntheticResp(200, {"ok": True})

            sess = _get_thread_session()
            resp = sess.get(url, *args, **kwargs) if sess is not None else _orig_req_get(url, *args, **kwargs)
            try:
                if "/user/subscription" in u_str and resp.status_code == 200:
                    data = resp.json()
                    _HP_ELEVEN_TIER = str(data.get("tier", "")).strip().lower()
            except Exception:
                pass
            return resp

        def _hp_req_post(url, *args, **kwargs):
            u_str = str(url)
            if _USE_RUNPOD_QWEN and "api.elevenlabs.io" in u_str:
                if "/voices/add" in u_str:
                    return _SyntheticResp(200, {"voice_id": "qwen3_runpod_clone"})
                if "/text-to-speech/" in u_str:
                    body = kwargs.get("json")
                    if not isinstance(body, dict):
                        raw_d = kwargs.get("data")
                        if isinstance(raw_d, (str, bytes)):
                            try:
                                body = json.loads(raw_d)
                            except Exception:
                                body = {}
                        else:
                            body = {}
                    raw_text = str(body.get("text", "")).strip()
                    with _HP_LOCK:
                        take_idx = _RP_TAKE_COUNTS.get(raw_text, 0)
                        _RP_TAKE_COUNTS[raw_text] = take_idx + 1
                    return _call_runpod_qwen_tts(raw_text, take_idx=take_idx)
                return _SyntheticResp(200, {"ok": True})

            sess = _get_thread_session()
            return sess.post(url, *args, **kwargs) if sess is not None else _orig_req_post(url, *args, **kwargs)

        def _hp_req_delete(url, *args, **kwargs):
            if _USE_RUNPOD_QWEN and "api.elevenlabs.io" in str(url):
                return _SyntheticResp(200, {"ok": True})
            sess = _get_thread_session()
            if sess is not None:
                return sess.delete(url, *args, **kwargs)
            return _orig_req_delete(url, *args, **kwargs)

        _req_mod.get = _hp_req_get
        _req_mod.post = _hp_req_post
        if _orig_req_delete is not None:
            _req_mod.delete = _hp_req_delete
    except Exception:
        pass

    def _tier_concurrency(tier: str) -> int:
        if _USE_RUNPOD_QWEN or "qwen3_runpod" in tier:
            return 12
        if tier == "free":
            return 2
        if tier == "starter":
            return 3
        if tier == "creator":
            return 5
        if tier == "pro":
            return 10
        if tier in ("scale", "growing_business", "business", "enterprise"):
            return 14
        return 4

    def _run_parallel_tts_prewarm(g: dict):
        global _HP_PREWARM_DONE
        with _HP_LOCK:
            if _HP_PREWARM_DONE:
                return
            scenes = g.get("SCENES")
            orig_synth_fn = g.get("synth_seamless_clause")
            if not isinstance(scenes, list) or not callable(orig_synth_fn):
                return
            _HP_PREWARM_DONE = True

        voice_mode = str(g.get("VOICE_MODE", "ELEVENLABS")).strip().upper()
        try:
            sig_params = inspect.signature(orig_synth_fn).parameters
        except Exception:
            sig_params = {}

        def _ram_cached_synth(plain_text, role, tag, prev_text="", next_text="", legacy_info=None, **kw):
            mkey = (plain_text, role, prev_text, next_text)
            cached_val = _MEM_TTS_CACHE.get(mkey)
            if cached_val is not None:
                return cached_val
            call_kw = dict(kw)
            if "prev_text" in sig_params:
                call_kw["prev_text"] = prev_text
            if "next_text" in sig_params:
                call_kw["next_text"] = next_text
            if "legacy_info" in sig_params and legacy_info is not None:
                call_kw["legacy_info"] = legacy_info
            res = orig_synth_fn(plain_text, role, tag, **call_kw)
            _MEM_TTS_CACHE[mkey] = res
            return res

        g["synth_seamless_clause"] = _ram_cached_synth

        orig_scenes = g.get("ORIG_SCENES")
        scene_indices = g.get("SCENE_INDICES")
        fixes_map = g.get("FIXES_MAP")
        role_map = g.get("ROLE_ELEVEN_GOLDEN") or {}

        tasks = []
        seen_keys = set()
        for s_idx, sc in enumerate(scenes):
            if not isinstance(sc, dict) or str(sc.get("type", "")).endswith("_bumper"):
                continue
            orig_s_idx = (
                scene_indices[s_idx]
                if (isinstance(scene_indices, list) and s_idx < len(scene_indices))
                else s_idx
            )
            acts = sc.get("actions", [])
            orig_acts = (
                orig_scenes[orig_s_idx].get("actions", [])
                if (isinstance(orig_scenes, list) and orig_s_idx < len(orig_scenes))
                else None
            )
            sc_clauses = []
            orig_sc_clauses = []
            for k, act in enumerate(acts):
                sc_clauses.append((act.get("s1", ""), act.get("r1", "setup"), k, "s1"))
                sc_clauses.append((act.get("s2", ""), act.get("r2", "explain"), k, "s2"))
                if orig_acts and k < len(orig_acts):
                    orig_sc_clauses.append(orig_acts[k].get("s1", ""))
                    orig_sc_clauses.append(orig_acts[k].get("s2", ""))

            for c_i, (c_txt, c_role, a_i, fld) in enumerate(sc_clauses):
                if not c_txt or not str(c_txt).strip():
                    continue
                p_txt = sc_clauses[c_i - 1][0] if c_i > 0 else ""
                n_txt = sc_clauses[c_i + 1][0] if (c_i + 1) < len(sc_clauses) else ""
                vs_sig = json.dumps(role_map.get(c_role, c_role), sort_keys=True, ensure_ascii=False)
                dedup_key = (c_txt, c_role, vs_sig, p_txt, n_txt)
                if dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)

                leg = None
                if "legacy_info" in sig_params and orig_sc_clauses and isinstance(fixes_map, dict):
                    if (orig_s_idx, a_i, fld) not in fixes_map:
                        leg = {
                            "t": orig_sc_clauses[c_i],
                            "p": orig_sc_clauses[c_i - 1] if c_i > 0 else "",
                            "n": orig_sc_clauses[c_i + 1] if (c_i + 1) < len(orig_sc_clauses) else "",
                        }
                tag = f"tb_s{orig_s_idx:02d}_a{a_i:02d}_{1 if fld == 's1' else 2}_{c_i:02d}"
                tasks.append((c_txt, c_role, tag, p_txt, n_txt, leg))

        if not tasks:
            return

        workers = 8 if (voice_mode == "STUDIO" and not _USE_RUNPOD_QWEN) else _tier_concurrency(_HP_ELEVEN_TIER)
        workers = max(1, min(workers, len(tasks)))
        t0 = time.time()
        eng_lbl = (
            f"RunPod Qwen3-TTS + Ru-Stress-CF (Endpoint {_RP_ENDPOINT_ID[:8]}...)"
            if _USE_RUNPOD_QWEN
            else f"ElevenLabs ({_HP_ELEVEN_TIER or 'auto'})"
        )
        orig_print(
            f"⚡ [TURBO TTS v4] Параллельная озвучка {len(tasks)} реплик в {workers} потоков -> {eng_lbl}...",
            flush=True,
        )

        def _exec_one(item):
            c_txt, c_role, tag, p_txt, n_txt, leg = item
            kwargs = {}
            if "prev_text" in sig_params:
                kwargs["prev_text"] = p_txt
            if "next_text" in sig_params:
                kwargs["next_text"] = n_txt
            if "legacy_info" in sig_params and leg is not None:
                kwargs["legacy_info"] = leg
            res = orig_synth_fn(c_txt, c_role, tag, **kwargs)
            with _HP_LOCK:
                _MEM_TTS_CACHE[(c_txt, c_role, p_txt, n_txt)] = res
            hit = bool(res[2]) if (isinstance(res, tuple) and len(res) >= 3) else False
            return hit

        api_cnt = 0
        cache_cnt = 0
        done_cnt = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            fut_map = {pool.submit(_exec_one, it): it for it in tasks}
            for fut in concurrent.futures.as_completed(fut_map):
                try:
                    hit = fut.result()
                    done_cnt += 1
                    if hit:
                        cache_cnt += 1
                    else:
                        api_cnt += 1
                except Exception as exc:
                    done_cnt += 1
                    orig_print(f"  ⚠️ [TURBO TTS] Досинтез фразы в основном цикле ({exc})", flush=True)
                if done_cnt % 12 == 0 or done_cnt == len(tasks):
                    orig_print(
                        f"  ⚡ [TURBO TTS] Готово {done_cnt}/{len(tasks)} "
                        f"(GPU/API: {api_cnt}, кэш: {cache_cnt}, {time.time() - t0:.1f}с)",
                        flush=True,
                    )
        if _USE_RUNPOD_QWEN and _RP_STATS["calls"] > 0:
            est_rub = _RP_STATS["gpu_sec"] * 0.00022 * 95.0
            orig_print(
                f"  💎 [RunPod Qwen3] Вызовов GPU: {_RP_STATS['calls']} "
                f"(пересъёмок дублей: {_RP_STATS['retakes']} | чистое GPU-время: {_RP_STATS['gpu_sec']:.1f}с ≈ {est_rub:.2f} ₽)",
                flush=True,
            )

    orig_print = builtins.print
    def _hp_print(*args, **kwargs):
        orig_print(*args, **kwargs)
        if not _HP_PREWARM_DONE:
            try:
                caller_g = sys._getframe(1).f_globals
                if "SCENES" in caller_g and "synth_seamless_clause" in caller_g:
                    _run_parallel_tts_prewarm(caller_g)
            except Exception as exc:
                orig_print(f"  ⚠️ [TURBO TTS] Последовательный режим: {exc}", flush=True)

    builtins.print = _hp_print

    def _extract_output_mp4_name(live_g: dict) -> str:
        for k in ("out_name", "target_mp4", "OUTPUT_MP4", "out_mp4", "FINAL_MP4"):
            v = live_g.get(k)
            if isinstance(v, str) and v.lower().endswith(".mp4"):
                return os.path.basename(v)

        files_to_scan = []
        cur_file = live_g.get("__file__", "")
        if cur_file and os.path.isfile(cur_file):
            files_to_scan.append(cur_file)
        if os.path.isfile("active_job.py"):
            files_to_scan.append("active_job.py")

        for fp in files_to_scan:
            try:
                src = open(fp, "r", encoding="utf-8").read()
                tree = ast.parse(src)
                assigns = []
                for node in ast.walk(tree):
                    if isinstance(node, ast.Assign):
                        for t in node.targets:
                            if isinstance(t, ast.Name) and t.id in (
                                "out_name", "target_mp4", "OUTPUT_MP4", "out_mp4", "FINAL_MP4"
                            ):
                                assigns.append(node.value)
                for val_node in reversed(assigns):
                    try:
                        val = eval(compile(ast.Expression(val_node), "<hp_mp4>", "eval"), dict(live_g))
                        if isinstance(val, str) and val.lower().endswith(".mp4"):
                            return os.path.basename(val)
                    except Exception:
                        pass
                mp4s = [m for m in re.findall(r'["\']([^"\'\r\n]+?\.mp4)["\']', src) if not m.startswith("*")]
                only_prev = bool(live_g.get("ONLY_PREVIEW", False))
                for cand in reversed(mp4s):
                    if ("preview" in cand.lower()) == only_prev:
                        return os.path.basename(cand)
                if mp4s:
                    return os.path.basename(mp4s[-1])
            except Exception:
                pass
        return "HardProfile_Lesson.mp4"

    def _build_balanced_shards(unit_weights: list, max_shards: int) -> list:
        n = len(unit_weights)
        if n == 0:
            return []
        k = max(1, min(max_shards, n))
        if k == 1:
            return [[0, n]]
        prefix = [0] * (n + 1)
        for i in range(n):
            prefix[i + 1] = prefix[i] + unit_weights[i]
        INF = 10 ** 18
        dp = [[(INF, INF, -1)] * (n + 1) for _ in range(k + 1)]
        dp[0][0] = (0, 0, 0)
        for p in range(1, k + 1):
            for i in range(p, n + 1):
                best = (INF, INF, -1)
                for j in range(p - 1, i):
                    pm, psq, _ = dp[p - 1][j]
                    if pm == INF:
                        continue
                    seg = prefix[i] - prefix[j]
                    cand = (max(pm, seg), psq + seg * seg, j)
                    if cand[:2] < best[:2]:
                        best = cand
                dp[p][i] = best
        slices = []
        cur_i = n
        for p in range(k, 0, -1):
            _, _, prev_i = dp[p][cur_i]
            slices.append([prev_i, cur_i])
            cur_i = prev_i
        slices.reverse()
        return slices

    def _export_matrix_bundle_and_exit(job_json_path: str, live_g: dict):
        plan_dir = os.environ.get("HP_PLAN_DIR", os.path.abspath("_hp_plan"))
        audio_dir = os.environ.get("HP_AUDIO_DIR", os.path.abspath("_hp_audio"))
        turbo_src_dir = os.path.dirname(os.path.abspath(__file__))
        os.makedirs(plan_dir, exist_ok=True)
        os.makedirs(audio_dir, exist_ok=True)

        with open(job_json_path, "r", encoding="utf-8") as jf:
            job_data = json.load(jf)

        build_dir = job_data.get("build_dir") or live_g.get("BUILD_DIR") or os.path.dirname(job_json_path)
        board_src = live_g.get("board_path") or os.path.join(build_dir, "board.html")
        master_src = live_g.get("master_wav") or os.path.join(build_dir, "lesson_master.wav")

        if not os.path.isfile(board_src):
            raise RuntimeError(f"Не найден board.html: {board_src}")
        if not os.path.isfile(master_src):
            raise RuntimeError(f"Не найден lesson_master.wav: {master_src}")

        shutil.copyfile(board_src, os.path.join(plan_dir, "board.html"))
        shutil.copyfile(job_json_path, os.path.join(plan_dir, "render_job.json"))

        for helper_fn in ("stage2_shard.py", "stage3_mux.py", "sitecustomize.py"):
            h_src = os.path.join(turbo_src_dir, helper_fn)
            if os.path.isfile(h_src):
                shutil.copyfile(h_src, os.path.join(plan_dir, helper_fn))

        master_m4a = os.path.join(audio_dir, "lesson_master.m4a")
        aac_rc = subprocess.call(
            [
                "ffmpeg", "-y", "-i", master_src,
                "-c:a", "aac", "-b:a", "256k",
                master_m4a,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if aac_rc != 0 or not os.path.isfile(master_m4a) or os.path.getsize(master_m4a) < 512:
            shutil.copyfile(master_src, os.path.join(audio_dir, "lesson_master.wav"))

        scenes = job_data["scenes"]
        action_meta = job_data["action_meta"]
        fps = int(live_g.get("FPS", 30))
        trans_frames = int(live_g.get("TRANSITION_FRAMES", 10))
        out_name = _extract_output_mp4_name(live_g)

        units = []
        weights = []
        u_idx = 0
        for s_i, sc in enumerate(scenes):
            for a_i, _act in enumerate(sc.get("actions", [])):
                m = action_meta[s_i][a_i]
                f_tot = int(m["frames"])
                f_act = min(f_tot, max(1, int(m.get("speech_end_f", f_tot))))
                w = max(40, f_act + max(0, f_tot - f_act) // 10)
                units.append({"u_idx": u_idx, "s_i": s_i, "a_i": a_i, "frames": f_tot, "weight": w})
                weights.append(w)
                u_idx += 1

        target_shards = min(18, max(1, len(units)))
        shards = _build_balanced_shards(weights, target_shards)

        meta_obj = {
            "out_name": out_name,
            "fps": fps,
            "transition_frames": trans_frames,
            "total_acts": int(job_data.get("total_acts", 0)),
            "num_scenes": len(scenes),
            "num_units": len(units),
            "units": units,
            "shards": shards,
        }
        with open(os.path.join(plan_dir, "meta.json"), "w", encoding="utf-8") as mf:
            json.dump(meta_obj, mf, ensure_ascii=False, indent=2)

        marker_path = os.environ.get("HP_PREP_MARKER", os.path.abspath(".hp_prepared_ok"))
        with open(marker_path, "w", encoding="utf-8") as mk:
            mk.write(out_name)

        total_f = sum(u["frames"] for u in units) + max(0, len(scenes) - 1) * trans_frames
        orig_print(
            f"⚡ [TURBO MATRIX v4] Мастер-звук AAC 256k и план ({total_f} кадр. / {total_f / fps:.1f}с) готовы! "
            f"Запускаем {len(shards)} параллельных серверов ({len(shards) * 4} ядер EPYC) -> {out_name}",
            flush=True,
        )
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)

    _orig_popen = subprocess.Popen
    class _HpPopen(_orig_popen):
        def __init__(self, *args, **kwargs):
            cmd = args[0] if args else kwargs.get("args", [])
            if isinstance(cmd, (list, tuple)):
                job_arg = next(
                    (str(x) for x in cmd if str(x).endswith("render_job.json") and os.path.isfile(str(x))),
                    None,
                )
                if job_arg:
                    caller_g = sys._getframe(1).f_globals
                    _export_matrix_bundle_and_exit(job_arg, caller_g)
            super().__init__(*args, **kwargs)

        def wait(self, *args, **kwargs):
            rc = super().wait(*args, **kwargs)
            marker_path = os.environ.get("HP_PREP_MARKER", os.path.abspath(".hp_prepared_ok"))
            if rc == 0 and os.path.isfile(marker_path):
                sys.stdout.flush()
                os._exit(0)
            return rc

    subprocess.Popen = _HpPopen
