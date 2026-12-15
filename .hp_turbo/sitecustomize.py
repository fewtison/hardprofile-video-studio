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
_RP_STATS = {"batches": 0, "phrases": 0, "gpu_sec": 0.0, "retakes": 0, "saved_retakes": 0}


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
                        adapter = HTTPAdapter(pool_connections=24, pool_maxsize=24)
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

        # ------------------------------------------------------------------
        # DYNAMIC MICRO-BATCHING MULTIPLEXER FOR RUNPOD QWEN3-TTS
        # Collects concurrent phrase requests arriving within 90ms window,
        # sorts by text length for minimal GPU padding, and dispatches
        # tensor-batched `texts: [...]` jobs (6 phrases/batch, up to 6 GPUs)
        # ------------------------------------------------------------------
        _BATCH_COND = threading.Condition()
        _PENDING_ITEMS = []  # list of (text, take_idx, concurrent.futures.Future)
        _DISPATCHER_STARTED = False
        # Strictly gated to 3 in-flight chunks (5 phrases each):
        # • Reuses 2-3 warm GPUs back-to-back with 0 extra cold-starts
        # • Each 5-phrase chunk finishes in ~20-35s and IMMEDIATELY writes .wav files to eleven_cache!
        _GPU_BATCH_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=3)

        def _cancel_runpod_job(sess, rp_headers: dict, job_id: str):
            if not job_id:
                return
            cancel_url = f"https://api.runpod.ai/v2/{_RP_ENDPOINT_ID}/cancel/{job_id}"
            try:
                if sess is not None:
                    sess.post(cancel_url, headers=rp_headers, timeout=8)
                else:
                    _orig_req_post(cancel_url, headers=rp_headers, timeout=8)
            except Exception:
                pass

        def _execute_runpod_batch(batch_items: list):
            """Sends a compact 5-phrase chunk to RunPod in ONE GPU job (~25s, <1MB JSON)."""
            sess = _get_thread_session()
            rp_headers = {
                "Authorization": f"Bearer {_RP_API_KEY}",
                "Content-Type": "application/json",
            }
            run_url = f"https://api.runpod.ai/v2/{_RP_ENDPOINT_ID}/run"

            indexed = list(enumerate(batch_items))
            indexed.sort(key=lambda pair: len(pair[1][0]))

            texts_payload = [pair[1][0] for pair in indexed]
            batch_take = max(int(pair[1][1]) for pair in indexed)

            if len(texts_payload) == 1:
                payload = {
                    "input": {
                        "mode": "tts",
                        "text": texts_payload[0],
                        "take_idx": batch_take,
                        "temperature": 0.32,
                        "subtalker_temperature": 0.32,
                        "top_p": 0.80,
                        "output_format": "mp3_44100_256",
                    }
                }
            else:
                payload = {
                    "input": {
                        "mode": "tts",
                        "texts": texts_payload,
                        "take_idx": batch_take,
                        "temperature": 0.32,
                        "subtalker_temperature": 0.32,
                        "top_p": 0.80,
                        "output_format": "mp3_44100_256",
                    }
                }

            last_err = ""
            for attempt in range(3):
                job_id = None
                try:
                    r_sub = (
                        sess.post(run_url, headers=rp_headers, json=payload, timeout=30)
                        if sess is not None
                        else _orig_req_post(run_url, headers=rp_headers, json=payload, timeout=30)
                    )
                    if r_sub.status_code >= 500 or r_sub.status_code == 429:
                        last_err = f"HTTP {r_sub.status_code}: {r_sub.text[:200]}"
                        time.sleep(1.5 * (attempt + 1))
                        continue
                    if r_sub.status_code != 200:
                        err_resp = _SyntheticResp(r_sub.status_code, text=f"RunPod submit error: {r_sub.text[:300]}")
                        for _, (_, _, fut) in indexed:
                            if not fut.done():
                                fut.set_result(err_resp)
                        return

                    sub_j = r_sub.json()
                    job_id = sub_j.get("id")
                    if not job_id:
                        last_err = f"No job_id: {sub_j}"
                        time.sleep(0.8)
                        continue

                    status_url = f"https://api.runpod.ai/v2/{_RP_ENDPOINT_ID}/status/{job_id}"
                    t_queue_start = time.time()
                    t_exec_start = None
                    poll_delay = 0.40

                    while True:
                        now = time.time()
                        if t_exec_start is None:
                            # Waiting for cold pull / worker allocation: allow up to 260s
                            if (now - t_queue_start) > 260.0:
                                last_err = "Queue/cold-start exceeded 260s"
                                _cancel_runpod_job(sess, rp_headers, job_id)
                                break
                        else:
                            # Actively executing 5 phrases on GPU: allow up to 180s (~6x normal 30s)
                            if (now - t_exec_start) > 180.0:
                                last_err = "Active GPU execution of 5-phrase chunk exceeded 180s"
                                _cancel_runpod_job(sess, rp_headers, job_id)
                                break

                        time.sleep(poll_delay)
                        poll_delay = min(0.90, poll_delay * 1.10)
                        r_st = (
                            sess.get(status_url, headers=rp_headers, timeout=30)
                            if sess is not None
                            else _orig_req_get(status_url, headers=rp_headers, timeout=30)
                        )
                        if r_st.status_code >= 500 or r_st.status_code == 429:
                            continue
                        if r_st.status_code != 200:
                            last_err = f"Status HTTP {r_st.status_code}: {r_st.text[:200]}"
                            _cancel_runpod_job(sess, rp_headers, job_id)
                            break

                        st_j = r_st.json()
                        st = str(st_j.get("status", "")).upper()
                        if st == "IN_PROGRESS" and t_exec_start is None:
                            t_exec_start = time.time()
                        elif st == "COMPLETED":
                            out_obj = st_j.get("output") or {}
                            if len(texts_payload) == 1:
                                b64_single = out_obj.get("audio_b64", "")
                                b64_list = [b64_single] if b64_single else (out_obj.get("audios_b64") or [])
                            else:
                                b64_list = out_obj.get("audios_b64") or []

                            if len(b64_list) != len(indexed):
                                last_err = f"Batch size mismatch ({len(b64_list)} != {len(indexed)})"
                                break

                            gen_s = float(out_obj.get("gen_sec", 0.0) or 0.0)
                            with _HP_LOCK:
                                _RP_STATS["batches"] += 1
                                _RP_STATS["phrases"] += len(indexed)
                                _RP_STATS["gpu_sec"] += gen_s
                                if batch_take > 0:
                                    _RP_STATS["retakes"] += len(indexed)

                            for b64_aud, (_orig_i, (_txt, _tk, fut)) in zip(b64_list, indexed):
                                raw_mp3 = base64.b64decode(b64_aud)
                                if not fut.done():
                                    fut.set_result(_SyntheticResp(200, content=raw_mp3))
                            return

                        elif st in ("FAILED", "CANCELLED", "TIMED_OUT"):
                            last_err = f"RunPod job {st}: {st_j}"
                            break
                except Exception as exc:
                    last_err = str(exc)
                    _cancel_runpod_job(sess, rp_headers, job_id)
                    time.sleep(1.0 * (attempt + 1))

            fail_resp = _SyntheticResp(502, text=f"RunPod Qwen3 chunk failed after 3 tries: {last_err[:300]}")
            for _, (_, _, fut) in indexed:
                if not fut.done():
                    fut.set_result(fail_resp)

        def _batch_collector_loop():
            CHUNK_MAX = 5
            WINDOW_SEC = 0.120
            while True:
                with _BATCH_COND:
                    while not _PENDING_ITEMS:
                        _BATCH_COND.wait()
                    t_deadline = time.time() + WINDOW_SEC
                    while len(_PENDING_ITEMS) < 120:
                        rem = t_deadline - time.time()
                        if rem <= 0:
                            break
                        _BATCH_COND.wait(timeout=rem)

                    snapshot = list(_PENDING_ITEMS)
                    _PENDING_ITEMS.clear()

                by_take = {}
                for it in snapshot:
                    by_take.setdefault(it[1], []).append(it)

                for _tk, group in sorted(by_take.items()):
                    # Sort globally by length and slice into fast 5-phrase streaming chunks!
                    group.sort(key=lambda x: len(x[0]))
                    for i in range(0, len(group), CHUNK_MAX):
                        chunk = group[i : i + CHUNK_MAX]
                        _GPU_BATCH_POOL.submit(_execute_runpod_batch, chunk)

        def _enqueue_runpod_qwen_tts(text: str, take_idx: int) -> _SyntheticResp:
            global _DISPATCHER_STARTED
            fut = concurrent.futures.Future()
            with _BATCH_COND:
                if not _DISPATCHER_STARTED:
                    _DISPATCHER_STARTED = True
                    th = threading.Thread(target=_batch_collector_loop, daemon=True)
                    th.start()
                _PENDING_ITEMS.append((text, int(take_idx), fut))
                _BATCH_COND.notify()
            return fut.result(timeout=900.0)

        def _hp_req_get(url, *args, **kwargs):
            global _HP_ELEVEN_TIER
            u_str = str(url)
            if _USE_RUNPOD_QWEN and "api.elevenlabs.io" in u_str:
                if "/user/subscription" in u_str:
                    _HP_ELEVEN_TIER = "qwen3_runpod"
                    return _SyntheticResp(200, {
                        "tier": "qwen3_runpod (RunPod GPU Batch • Ru-Stress-CF)",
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
                    if getattr(_tls_local, "last_tts_text", None) == raw_text:
                        take_idx = int(getattr(_tls_local, "last_tts_take", 0)) + 1
                    else:
                        take_idx = 0
                    _tls_local.last_tts_text = raw_text
                    _tls_local.last_tts_take = take_idx
                    return _enqueue_runpod_qwen_tts(raw_text, take_idx=take_idx)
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

    def _install_qwen3_prosody_calibrator(g: dict):
        """Replaces hyper-sensitive ElevenLabs pause detector with physical Qwen3 glitch detector."""
        if not _USE_RUNPOD_QWEN:
            return
        orig_inspect = g.get("inspect_prosody")
        orig_has_anom = g.get("has_prosody_anomaly")
        if not callable(orig_inspect) or not callable(orig_has_anom):
            return
        if getattr(orig_has_anom, "_hp_qwen3_calibrated", False):
            return

        import numpy as np

        def _qwen3_inspect(wav, sr, plain_text="", *args, **kwargs):
            info = orig_inspect(wav, sr, plain_text, *args, **kwargs)
            if isinstance(info, dict):
                try:
                    arr = np.asarray(wav, dtype=np.float32).squeeze()
                    if arr.ndim > 1:
                        arr = arr.mean(axis=1)
                    dur = len(arr) / float(max(1, sr))
                    alpha_n = max(1, len(re.sub(r"[^А-Яа-яЁёA-Za-z0-9]", "", str(plain_text))))
                    cps = alpha_n / max(0.05, dur)
                    peak = float(np.max(np.abs(arr))) if len(arr) else 0.0

                    # Compute true longest internal dead-air gap between first and last active frame
                    hop = max(1, int(0.020 * sr))
                    n_f = len(arr) // hop
                    max_dead_gap = 0.0
                    if n_f > 4 and peak > 0.01:
                        frames = arr[: n_f * hop].reshape(n_f, hop)
                        f_rms = np.sqrt(np.mean(frames * frames, axis=1))
                        thr = max(0.0035, float(np.max(f_rms)) * 0.045)
                        act_idx = np.where(f_rms >= thr)[0]
                        if len(act_idx) >= 2:
                            first_i, last_i = int(act_idx[0]), int(act_idx[-1])
                            cur_g = 0
                            best_g = 0
                            for fi in range(first_i, last_i + 1):
                                if f_rms[fi] < thr:
                                    cur_g += 1
                                    if cur_g > best_g:
                                        best_g = cur_g
                                else:
                                    cur_g = 0
                            max_dead_gap = best_g * 0.020

                    info["_qwen_phys"] = {
                        "dur": dur,
                        "alpha_n": alpha_n,
                        "cps": cps,
                        "peak": peak,
                        "max_dead_gap": max_dead_gap,
                    }
                except Exception:
                    pass
            return info

        def _qwen3_has_anomaly(info, *args, **kwargs):
            el_flag = bool(orig_has_anom(info, *args, **kwargs))
            if not el_flag:
                return False
            phys = info.get("_qwen_phys") if isinstance(info, dict) else None
            if not isinstance(phys, dict):
                return el_flag

            dur = phys["dur"]
            alpha_n = phys["alpha_n"]
            cps = phys["cps"]
            peak = phys["peak"]
            dead_gap = phys["max_dead_gap"]

            # True catastrophic defects: silence, decoder loop/runaway, skipped sentence, or >1.45s dead hole
            if dur < 0.42 or peak < 0.015:
                return True
            if dur > max(20.0, alpha_n * 0.22 + 4.5) or cps < 4.5:
                return True
            if alpha_n >= 16 and cps > 27.5:
                return True
            if dead_gap > 1.45:
                return True

            # Natural Qwen3 expressive pause (0.45s–1.35s) at em-dash/colon — accept without wasting GPU retakes!
            with _HP_LOCK:
                _RP_STATS["saved_retakes"] += 1
            return False

        _qwen3_has_anomaly._hp_qwen3_calibrated = True
        g["inspect_prosody"] = _qwen3_inspect
        g["has_prosody_anomaly"] = _qwen3_has_anomaly

    def _tier_concurrency(tier: str, n_tasks: int) -> int:
        if _USE_RUNPOD_QWEN or "qwen3_runpod" in tier:
            # Launch all uncached tasks simultaneously so the 90ms Batch Multiplexer sees the full wave at once!
            return max(1, min(128, n_tasks))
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

        _install_qwen3_prosody_calibrator(g)

        voice_mode = str(g.get("VOICE_MODE", "ELEVENLABS")).strip().upper()
        try:
            sig_params = inspect.signature(orig_synth_fn).parameters
        except Exception:
            sig_params = {}

        def _ram_cached_synth(plain_text, role, tag, prev_text="", next_text="", legacy_info=None, **kw):
            mkey = (plain_text, role, prev_text, next_text)
            cached_val = _MEM_TTS_CACHE.get(mkey)
            if cached_val is None and _USE_RUNPOD_QWEN:
                cached_val = _MEM_TTS_CACHE.get((plain_text, role))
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
            if _USE_RUNPOD_QWEN:
                _MEM_TTS_CACHE[(plain_text, role)] = res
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

        workers = 8 if (voice_mode == "STUDIO" and not _USE_RUNPOD_QWEN) else _tier_concurrency(_HP_ELEVEN_TIER, len(tasks))
        workers = max(1, min(workers, len(tasks)))
        t0 = time.time()
        eng_lbl = (
            f"RunPod Qwen3-TTS Baritone Stream×5 (Max 3 Warm GPUs) (Endpoint {_RP_ENDPOINT_ID[:8]}...)"
            if _USE_RUNPOD_QWEN
            else f"ElevenLabs ({_HP_ELEVEN_TIER or 'auto'})"
        )
        orig_print(
            f"⚡ [TURBO TTS v4.3 BARITONE] Пакетная озвучка {len(tasks)} реплик -> {eng_lbl}...",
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
                if _USE_RUNPOD_QWEN:
                    _MEM_TTS_CACHE[(c_txt, c_role)] = res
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
                if done_cnt % 5 == 0 or done_cnt == len(tasks):
                    orig_print(
                        f"  ⚡ [TURBO TTS] Готово {done_cnt}/{len(tasks)} "
                        f"(GPU: {api_cnt}, кэш: {cache_cnt}, {time.time() - t0:.1f}с)",
                        flush=True,
                    )
        if _USE_RUNPOD_QWEN and (_RP_STATS["batches"] > 0 or cache_cnt > 0):
            est_rub = _RP_STATS["gpu_sec"] * 0.00022 * 95.0
            orig_print(
                f"  💎 [RunPod Qwen3 Batch] Пачек GPU: {_RP_STATS['batches']} (фраз: {_RP_STATS['phrases']}, из кэша: {cache_cnt}) | "
                f"сэкономлено холостых дублей: {_RP_STATS['saved_retakes']} | "
                f"чистое GPU-время: {_RP_STATS['gpu_sec']:.1f}с ≈ {est_rub:.2f} ₽",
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
                "ffmpeg", "-y", "-loglevel", "error", "-i", master_src,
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
            f"⚡ [TURBO MATRIX v4.1] Мастер-звук AAC 256k и план ({total_f} кадр. / {total_f / fps:.1f}с) готовы! "
            f"Запускаем {len(shards)} параллельных серверов ({len(shards) * 4} ядер EPYC) -> {out_name}",
            flush=True,
        )
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


    # Intercept Step 3/4 ffmpeg DAW mastering in v16.2 scripts:
    # Replace ElevenLabs' bass-cutting / nasal-boosting EQ with warm chest-baritone mastering!
    if _USE_RUNPOD_QWEN:
        _orig_sub_run = subprocess.run
        _orig_sub_call = subprocess.call

        def _rewrite_eleven_eq_cmd(cmd):
            if not isinstance(cmd, (list, tuple)) or len(cmd) < 4:
                return cmd
            exe = os.path.basename(str(cmd[0])).lower()
            if "ffmpeg" not in exe:
                return cmd
            new_cmd = list(cmd)
            for idx_c in range(len(new_cmd) - 1):
                if str(new_cmd[idx_c]) in ("-af", "-filter:a"):
                    af_str = str(new_cmd[idx_c + 1])
                    if any(tok in af_str for tok in ("highpass", "equalizer", "treble", "acompressor", "loudnorm", "dynaudnorm")):
                        new_cmd[idx_c + 1] = (
                            "highpass=f=32,"
                            "equalizer=f=112:t=q:w=1.05:g=2.0,"
                            "equalizer=f=3400:t=q:w=1.4:g=-1.2,"
                            "alimiter=limit=0.93"
                        )
            return new_cmd

        def _hp_sub_run(*popenargs, **kwargs):
            if popenargs:
                popenargs = (_rewrite_eleven_eq_cmd(popenargs[0]),) + popenargs[1:]
            elif "args" in kwargs:
                kwargs = dict(kwargs)
                kwargs["args"] = _rewrite_eleven_eq_cmd(kwargs["args"])
            return _orig_sub_run(*popenargs, **kwargs)

        def _hp_sub_call(*popenargs, **kwargs):
            if popenargs:
                popenargs = (_rewrite_eleven_eq_cmd(popenargs[0]),) + popenargs[1:]
            elif "args" in kwargs:
                kwargs = dict(kwargs)
                kwargs["args"] = _rewrite_eleven_eq_cmd(kwargs["args"])
            return _orig_sub_call(*popenargs, **kwargs)

        subprocess.run = _hp_sub_run
        subprocess.call = _hp_sub_call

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
