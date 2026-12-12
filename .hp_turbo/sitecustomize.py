import ast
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

_HP_STAGE = os.environ.get("HP_STAGE", "").strip().upper()
_HP_LOCK = threading.Lock()
_HP_PREWARM_DONE = False
_HP_ELEVEN_TIER = os.environ.get("HP_ELEVEN_TIER", "").strip().lower()

def _find_system_chrome() -> str:
    env_c = os.environ.get("HP_SYSTEM_CHROME", "").strip()
    if env_c and os.path.exists(env_c):
        return env_c
    # Prefer official .deb Google Chrome pre-installed on GitHub ubuntu-latest (avoids Ubuntu 24.04 snap AppArmor)
    for cand in (
        "/usr/bin/google-chrome",
        "/usr/bin/google-chrome-stable",
    ):
        if os.path.exists(cand) and os.access(cand, os.X_OK):
            return cand
    return ""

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
        _orig_req_get = _req_mod.get

        def _hp_req_get(url, *args, **kwargs):
            global _HP_ELEVEN_TIER
            resp = _orig_req_get(url, *args, **kwargs)
            try:
                if "/user/subscription" in str(url) and resp.status_code == 200:
                    data = resp.json()
                    _HP_ELEVEN_TIER = str(data.get("tier", "")).strip().lower()
            except Exception:
                pass
            return resp

        _req_mod.get = _hp_req_get
    except Exception:
        pass

    def _tier_concurrency(tier: str) -> int:
        if tier == "free":
            return 2
        if tier == "starter":
            return 3
        if tier == "creator":
            return 4
        if tier == "pro":
            return 6
        if tier in ("scale", "growing_business", "enterprise"):
            return 8
        return 3

    def _run_parallel_tts_prewarm(g: dict):
        global _HP_PREWARM_DONE
        with _HP_LOCK:
            if _HP_PREWARM_DONE:
                return
            scenes = g.get("SCENES")
            synth_fn = g.get("synth_seamless_clause")
            if not isinstance(scenes, list) or not callable(synth_fn):
                return
            _HP_PREWARM_DONE = True

        voice_mode = str(g.get("VOICE_MODE", "ELEVENLABS")).strip().upper()
        try:
            sig_params = inspect.signature(synth_fn).parameters
        except Exception:
            sig_params = {}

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
                dedup_key = (c_txt, vs_sig, p_txt, n_txt)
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

        workers = 6 if voice_mode == "STUDIO" else _tier_concurrency(_HP_ELEVEN_TIER)
        workers = max(1, min(workers, len(tasks)))
        t0 = time.time()
        orig_print(
            f"⚡ [TURBO TTS] Параллельная озвучка {len(tasks)} реплик в {workers} потоков "
            f"(тариф: {_HP_ELEVEN_TIER or 'auto'})...",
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
            res = synth_fn(c_txt, c_role, tag, **kwargs)
            hit = bool(res[2]) if (isinstance(res, tuple) and len(res) >= 3) else False
            return hit

        api_cnt = 0
        cache_cnt = 0
        done_cnt = 0
        warn_cnt = 0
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
                    warn_cnt += 1
                    done_cnt += 1
                    orig_print(f"  ⚠️ [TURBO TTS] Досинтез фразы в основном цикле ({exc})", flush=True)
                if done_cnt % 10 == 0 or done_cnt == len(tasks):
                    orig_print(
                        f"  ⚡ [TURBO TTS] Прогресс {done_cnt}/{len(tasks)} "
                        f"(API: {api_cnt}, кэш: {cache_cnt}, {time.time() - t0:.1f}с)",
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

        # Up to 12 parallel 4-vCPU public GitHub servers (48 vCPUs total, leaving headroom under 20-job cap)
        target_shards = min(12, max(1, math.ceil(len(units) / 2.3)))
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
            f"⚡ [TURBO MATRIX] Мастер-звук и таймлайн ({total_f} кадр. / {total_f / fps:.1f}с) готовы! "
            f"Поднимаем {len(shards)} параллельных 4-ядерных серверов ({len(shards) * 4} ядер EPYC) -> {out_name}",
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
