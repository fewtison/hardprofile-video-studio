import base64
import json
import os
import pathlib
import shutil
import signal
import tempfile
import subprocess
import sys
import threading
import time


def _locate_file(root_dir: str, filename: str) -> str:
    direct = os.path.join(root_dir, filename)
    if os.path.isfile(direct):
        return direct
    for r, _dirs, files in os.walk(root_dir):
        if filename in files:
            return os.path.join(r, filename)
    raise FileNotFoundError(f"Не найден файл {filename} внутри {root_dir}")


def _jpeg_dimensions(data: bytes) -> tuple:
    n = len(data)
    if n < 4 or data[0] != 0xFF or data[1] != 0xD8:
        return (0, 0)
    i = 2
    while i < n - 9:
        if data[i] != 0xFF:
            i += 1
            continue
        while i < n and data[i] == 0xFF:
            i += 1
        if i >= n:
            break
        marker = data[i]
        i += 1
        if marker in (0xD8, 0xD9) or (0xD0 <= marker <= 0xD7) or marker == 0x01:
            continue
        if i + 2 > n:
            break
        seg_len = (data[i] << 8) | data[i + 1]
        if seg_len < 2 or i + seg_len > n:
            break
        if marker in (0xC0, 0xC1, 0xC2, 0xC3):
            if i + 7 <= n:
                h = (data[i + 3] << 8) | data[i + 4]
                w = (data[i + 5] << 8) | data[i + 6]
                return (w, h)
            break
        i += seg_len
    return (0, 0)


def _split_local_workers(weights: list, max_w: int) -> list:
    n = len(weights)
    if n == 0:
        return []
    k = max(1, min(max_w, n))
    if k == 1:
        return [(0, n)]
    prefix = [0] * (n + 1)
    for i in range(n):
        prefix[i + 1] = prefix[i] + weights[i]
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
    out = []
    cur_i = n
    for p in range(k, 0, -1):
        _, _, prev_i = dp[p][cur_i]
        out.append((prev_i, cur_i))
        cur_i = prev_i
    out.reverse()
    return out


def run_local_worker(plan_dir: str, out_dir: str, shard_id: int, worker_id: int, unit_indices: list):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    try:
        import sitecustomize as _sc  # noqa: F401
    except Exception:
        pass

    hb = {
        "ts": time.time(),
        "limit": 45.0,
        "desc": "инициализация Playwright",
        "done": False,
        "js_errors": [],
    }

    def _touch(desc: str, limit: float = 35.0):
        hb["ts"] = time.time()
        hb["limit"] = limit
        hb["desc"] = desc

    def _watchdog_daemon():
        while not hb["done"]:
            time.sleep(1.2)
            if hb["done"]:
                return
            age = time.time() - hb["ts"]
            if age > hb["limit"]:
                js_tail = "; ".join(hb["js_errors"][-3:]) if hb["js_errors"] else "нет"
                print(
                    f"\n⏱️ [WATCHDOG Сервер #{shard_id+1} • Ядро {worker_id+1}] "
                    f"Превышен лимит {hb['limit']:.0f}с на шаге «{hb['desc']}» (JS ошибки: {js_tail})!",
                    flush=True,
                )
                sys.stdout.flush()
                sys.stderr.flush()
                os._exit(86)

    wd_thread = threading.Thread(target=_watchdog_daemon, daemon=True)
    wd_thread.start()

    from playwright.sync_api import sync_playwright
    pfx = os.environ.get("HP_FILE_PREFIX", "")

    with open(_locate_file(plan_dir, f"{pfx}meta.json"), "r", encoding="utf-8") as mf:
        meta = json.load(mf)
    with open(_locate_file(plan_dir, f"{pfx}render_job.json"), "r", encoding="utf-8") as jf:
        job = json.load(jf)

    fps = int(meta["fps"])
    vid_w = int(meta.get("width", 1920))
    vid_h = int(meta.get("height", 1080))
    total_acts = int(meta["total_acts"])
    all_units = meta["units"]
    units = [all_units[idx] for idx in unit_indices if 0 <= idx < len(all_units)]
    scenes = job["scenes"]
    action_meta = job["action_meta"]

    pending_check = []
    for u in units:
        u_idx = int(u["u_idx"])
        s_i = int(u["s_i"])
        a_i = int(u["a_i"])
        acts = scenes[s_i].get("actions", [])
        seg_p = os.path.join(out_dir, f"{pfx}seg_u{u_idx:04d}.mp4")
        ok = os.path.isfile(seg_p) and os.path.getsize(seg_p) > 1024
        if ok and a_i == 0 and not os.path.isfile(os.path.join(out_dir, f"{pfx}first_{s_i:02d}.jpg")):
            ok = False
        if ok and acts and a_i == len(acts) - 1 and not os.path.isfile(os.path.join(out_dir, f"{pfx}last_{s_i:02d}.jpg")):
            ok = False
        if not ok:
            pending_check.append(u_idx)
    if not pending_check:
        hb["done"] = True
        os._exit(0)

    act_offsets = [0]
    frame_offsets = [0]
    for s_i, sc in enumerate(scenes):
        n_spoken = 0 if str(sc.get("type", "")).endswith("_bumper") else len(sc.get("actions", []))
        act_offsets.append(act_offsets[-1] + n_spoken)
        frame_offsets.append(frame_offsets[-1] + sum(int(m["frames"]) for m in action_meta[s_i]))

    board_path = os.path.abspath(_locate_file(plan_dir, f"{pfx}board.html"))
    board_url = pathlib.Path(board_path).as_uri()

    x264_cmd_base = [
        "ffmpeg", "-y", "-loglevel", "error", "-nostats",
        "-f", "image2pipe", "-vcodec", "mjpeg", "-framerate", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "veryfast", "-tune", "stillimage", "-crf", "21",
        "-threads", "1",
        "-bf", "0",
        "-pix_fmt", "yuv420p", "-profile:v", "high", "-level:v", "4.1",
        "-r", str(fps), "-video_track_timescale", "15360",
        "-x264-params", "stitchable=1",
    ]

    launch_args = [
        "--no-sandbox",
        "--disable-setuid-sandbox",
        "--disable-dev-shm-usage",
        "--disable-gpu",
        "--disable-crash-reporter",
        "--disable-breakpad",
        "--no-first-run",
        "--disable-background-timer-throttling",
        "--disable-backgrounding-occluded-windows",
        "--disable-renderer-backgrounding",
        "--allow-file-access-from-files",
        f"--window-size={vid_w},{vid_h}",
        "--hide-scrollbars",
        "--mute-audio",
    ]

    p = sync_playwright().start()
    _touch("запуск headless Chrome", limit=50.0)
    try:
        browser = p.chromium.launch(args=launch_args, timeout=25000)
    except Exception:
        _touch("доустановка браузера Chromium", limit=105.0)
        subprocess.run([sys.executable, "-m", "playwright", "install", "chromium"], check=True, timeout=90)
        browser = p.chromium.launch(args=launch_args, timeout=25000)

    page = None
    for attempt in range(3):
        _touch(f"загрузка board.html (попытка {attempt+1}/3)", limit=40.0)
        try:
            if page is not None:
                try:
                    page.close()
                except Exception:
                    pass
            page = browser.new_page(viewport={"width": vid_w, "height": vid_h}, device_scale_factor=1)
            page.set_default_timeout(22000)
            page.set_default_navigation_timeout(22000)
            page.on("pageerror", lambda err: hb["js_errors"].append(str(err)))
            page.goto(board_url, wait_until="domcontentloaded", timeout=20000)
            page.wait_for_function("window.__BOARD_READY__ === true || (!window.MathJax && typeof window.initScene === 'function' && document.readyState === 'complete')", timeout=20000)
            break
        except Exception:
            if attempt == 2:
                hb["done"] = True
                raise
            time.sleep(0.6)

    cdp = None
    cdp_mode = 0
    try:
        cdp = page.context.new_cdp_session(page)
    except Exception:
        cdp_mode = -1

    def set_frame_state(prog: float, e_val: float, gf: int):
        if cdp is not None and cdp_mode == 1:
            try:
                cdp.send("Runtime.evaluate", {
                    "expression": f"window.setVoiceEnergy({e_val:.5f},{gf});window.setActionProgress({prog:.6f});",
                    "returnByValue": False,
                })
                return
            except Exception:
                pass
        page.evaluate(
            "([pr, ev, gf]) => { window.setVoiceEnergy(ev, gf); window.setActionProgress(pr); }",
            [prog, e_val, gf],
        )

    def grab_jpeg(qual: int) -> bytes:
        nonlocal cdp_mode
        if cdp is not None and cdp_mode >= 0:
            try:
                res = cdp.send("Page.captureScreenshot", {
                    "format": "jpeg",
                    "quality": qual,
                    "optimizeForSpeed": True,
                })
                raw = base64.b64decode(res["data"])
                if cdp_mode == 0:
                    if _jpeg_dimensions(raw) != (vid_w, vid_h):
                        cdp_mode = -1
                        return page.screenshot(type="jpeg", quality=qual, timeout=12000)
                    cdp_mode = 1
                return raw
            except Exception:
                cdp_mode = -1
        return page.screenshot(type="jpeg", quality=qual, timeout=12000)

    cur_scene_idx = None

    for u in units:
        u_idx = int(u["u_idx"])
        s_i = int(u["s_i"])
        a_i = int(u["a_i"])
        sc = scenes[s_i]
        acts = sc.get("actions", [])
        if not acts:
            continue

        seg_path = os.path.join(out_dir, f"{pfx}seg_u{u_idx:04d}.mp4")
        unit_already_ok = os.path.isfile(seg_path) and os.path.getsize(seg_path) > 1024
        if unit_already_ok and a_i == 0 and not os.path.isfile(os.path.join(out_dir, f"{pfx}first_{s_i:02d}.jpg")):
            unit_already_ok = False
        if unit_already_ok and a_i == len(acts) - 1 and not os.path.isfile(os.path.join(out_dir, f"{pfx}last_{s_i:02d}.jpg")):
            unit_already_ok = False
        if unit_already_ok:
            continue

        is_bumper = str(sc.get("type", "")).endswith("_bumper")

        if cur_scene_idx != s_i:
            _touch(f"initScene (сцена {s_i+1})", limit=40.0)
            pct0 = 100.0 if sc.get("type") == "outro_bumper" else (act_offsets[s_i] / max(1, total_acts)) * 100.0
            page.evaluate("([sc, pct]) => window.initScene(sc, pct)", [sc, pct0])
            cur_scene_idx = s_i

            if a_i > 0:
                ff_done_a = act_offsets[s_i]
                ff_gf = frame_offsets[s_i]
                for prev_a in range(a_i):
                    _touch(f"промотка сцены {s_i+1} к шагу {a_i+1}", limit=40.0)
                    if not is_bumper:
                        ff_done_a += 1
                    prev_pct = 100.0 if sc.get("type") == "outro_bumper" else (ff_done_a / max(1, total_acts)) * 100.0
                    pm = action_meta[s_i][prev_a]
                    p_tot = int(pm["frames"])
                    p_act = min(p_tot, max(1, int(pm.get("speech_end_f", p_tot))))
                    p_scale = p_tot / float(max(1, p_act))
                    p_payload = dict(acts[prev_a])
                    p_payload["s1"] = str(p_payload.get("s1", "")).replace("\u0301", "")
                    p_payload["s2"] = str(p_payload.get("s2", "")).replace("\u0301", "")
                    p_payload["b1_end_ratio"] = min(0.68, float(pm["b1_end"]) * p_scale)
                    p_payload["b2_start_ratio"] = min(0.82, float(pm["b2_start"]) * p_scale)
                    ff_gf += p_tot
                    page.evaluate(
                        """([a, pct, gf]) => {
                            window.prepareAction(a, pct);
                            for (let k = 0; k < 24; k++) {
                                window.setVoiceEnergy(0.0, gf);
                                window.setActionProgress(1.0);
                            }
                        }""",
                        [p_payload, prev_pct, ff_gf],
                    )

        done_a = act_offsets[s_i] + (0 if is_bumper else (a_i + 1))
        global_f = frame_offsets[s_i] + sum(int(action_meta[s_i][k]["frames"]) for k in range(a_i))
        pct = 100.0 if sc.get("type") == "outro_bumper" else (done_a / max(1, total_acts)) * 100.0

        m = action_meta[s_i][a_i]
        total_f = int(m["frames"])
        active_f = min(total_f, max(1, int(m.get("speech_end_f", total_f))))
        energies = m["energies"]
        scale_act = total_f / float(max(1, active_f))

        act_payload = dict(acts[a_i])
        act_payload["s1"] = str(act_payload.get("s1", "")).replace("\u0301", "")
        act_payload["s2"] = str(act_payload.get("s2", "")).replace("\u0301", "")
        act_payload["b1_end_ratio"] = min(0.68, float(m["b1_end"]) * scale_act)
        act_payload["b2_start_ratio"] = min(0.82, float(m["b2_start"]) * scale_act)

        _touch(f"prepareAction + аудит границ (сцена {s_i+1}, шаг {a_i+1})", limit=40.0)
        page.evaluate("([a, pct]) => window.prepareAction(a, pct)", [act_payload, pct])
        bounds = page.evaluate("() => window.auditViewportBounds()")
        if bounds.get("maxBottom", 0) > (vid_h - 4) and not is_bumper:
            hb["done"] = True
            raise RuntimeError(
                f"Выход за нижнюю границу {vid_w}x{vid_h}: {bounds['maxBottom']}px (сцена {s_i+1}, шаг {a_i+1})!"
            )

        tmp_seg_path = os.path.join(out_dir, f"_tmp_{pfx}seg_u{u_idx:04d}.mp4")
        err_log_path = os.path.join(out_dir, f"{pfx}seg_u{u_idx:04d}.err")
        err_f = open(err_log_path, "wb")
        ff_proc = subprocess.Popen(
            x264_cmd_base + [tmp_seg_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=err_f,
            close_fds=True,
        )

        try:
            last_still = None
            for f_i in range(active_f):
                if (f_i & 15) == 0:
                    _touch(f"сцена {s_i+1} шаг {a_i+1} (кадр {f_i}/{active_f})", limit=40.0)
                global_f += 1
                prog = (f_i + 1) / float(active_f)
                e_val = energies[f_i] if f_i < len(energies) else 0.0
                set_frame_state(prog, e_val, global_f)
                jpg_bytes = grab_jpeg(86)
                if a_i == 0 and f_i == 0:
                    with open(os.path.join(out_dir, f"{pfx}first_{s_i:02d}.jpg"), "wb") as fj:
                        fj.write(jpg_bytes)
                last_still = jpg_bytes
                ff_proc.stdin.write(jpg_bytes)

            _touch(f"финализация хвоста сцены {s_i+1} шага {a_i+1}", limit=40.0)
            tail_frames = total_f - active_f
            decay_n = min(4, max(0, tail_frames))
            for _ in range(decay_n):
                global_f += 1
                set_frame_state(1.0, 0.0, global_f)
                last_still = grab_jpeg(91)
                ff_proc.stdin.write(last_still)

            rem_still = tail_frames - decay_n
            if rem_still > 0:
                set_frame_state(1.0, 0.0, global_f + 1)
                last_still = grab_jpeg(92)
                for _ in range(rem_still):
                    global_f += 1
                    ff_proc.stdin.write(last_still)

            if a_i == len(acts) - 1 and last_still is not None:
                with open(os.path.join(out_dir, f"{pfx}last_{s_i:02d}.jpg"), "wb") as lj:
                    lj.write(last_still)

            ff_proc.stdin.close()
            ff_proc.wait(timeout=25)
        finally:
            try:
                err_f.close()
            except Exception:
                pass
            if ff_proc.poll() is None:
                try:
                    ff_proc.kill()
                except Exception:
                    pass

        if ff_proc.returncode != 0:
            err_txt = ""
            if os.path.isfile(err_log_path):
                err_txt = open(err_log_path, "r", encoding="utf-8", errors="ignore").read()[-350:]
            hb["done"] = True
            raise RuntimeError(f"FFmpeg x264 error on seg_u{u_idx:04d}: {err_txt}")

        if os.path.isfile(err_log_path):
            try:
                os.remove(err_log_path)
            except Exception:
                pass
        os.replace(tmp_seg_path, seg_path)

        lbl = sc.get("type", "SCENE").upper() if is_bumper else f"Такт {done_a:02d}/{total_acts}"
        print(f"  ✓ [Сервер #{shard_id+1} • Ядро {worker_id+1}] Сцена {s_i+1} • {lbl} ({total_f} кадр.)", flush=True)

    # All MP4 segments & transition JPEGs are safely on disk!
    # Set 3s teardown watchdog and exit via os._exit(0) so Playwright Node IPC NEVER hangs!
    _touch("закрытие браузера", limit=4.0)
    try:
        browser.close()
    except Exception:
        pass
    hb["done"] = True
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def _kill_proc_group(pr: subprocess.Popen):
    if pr is None:
        return
    try:
        if hasattr(os, "killpg"):
            os.killpg(pr.pid, signal.SIGKILL)
        else:
            pr.kill()
    except Exception:
        try:
            pr.kill()
        except Exception:
            pass


def _spawn_worker_proc(plan_dir: str, out_dir: str, log_dir: str, shard_id: int, w_i: int, unit_csv: str, env: dict):
    log_path = os.path.join(log_dir, f"worker_{w_i}_{int(time.time()*1000)}.log")
    log_f = open(log_path, "w", encoding="utf-8")
    kw = {"close_fds": True}
    if hasattr(os, "killpg"):
        kw["start_new_session"] = True
    # Redirect stdin=DEVNULL and stdout/stderr to file (ZERO pipe FDs inherited by Chrome/Node!)
    pr = subprocess.Popen(
        [
            sys.executable, "-u", os.path.abspath(__file__),
            "--worker-units", plan_dir, out_dir,
            str(shard_id), str(w_i), unit_csv,
        ],
        stdin=subprocess.DEVNULL,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        env=env,
        **kw,
    )
    log_f.close()
    return pr, log_path


def _supervise_unit_batches(plan_dir: str, out_dir: str, shard_id: int, batches: list, hard_timeout: float = 360.0):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    env = os.environ.copy()
    old_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{script_dir}:{old_pp}" if old_pp else script_dir

    log_dir = tempfile.mkdtemp(prefix=f"hp_sh{shard_id}_")
    slots = []
    for w_i, u_list in enumerate(batches):
        if not u_list:
            continue
        u_csv = ",".join(str(x) for x in u_list)
        pr, lp = _spawn_worker_proc(plan_dir, out_dir, log_dir, shard_id, w_i, u_csv, env)
        slots.append({"w_i": w_i, "u_csv": u_csv, "pr": pr, "lp": lp, "pos": 0, "retries": 0, "done": False})

    def _drain_logs():
        for sl in slots:
            lp = sl["lp"]
            if os.path.isfile(lp):
                try:
                    with open(lp, "r", encoding="utf-8", errors="replace") as rf:
                        rf.seek(sl["pos"])
                        chunk = rf.read()
                        if chunk:
                            sl["pos"] = rf.tell()
                            print(chunk, end="", flush=True)
                except Exception:
                    pass

    t0 = time.time()
    while True:
        _drain_logs()
        all_done = True
        for sl in slots:
            if sl["done"]:
                continue
            rc = sl["pr"].poll()
            if rc is None:
                all_done = False
                continue

            _kill_proc_group(sl["pr"])
            _drain_logs()

            if rc == 0:
                sl["done"] = True
            elif rc == 86 and sl["retries"] < 2:
                sl["retries"] += 1
                print(
                    f"🔄 [Авто-перезапуск Сервер #{shard_id+1}] Ядро #{sl['w_i']+1} дорендеривает с места остановки...",
                    flush=True,
                )
                pr_new, lp_new = _spawn_worker_proc(plan_dir, out_dir, log_dir, shard_id, sl["w_i"], sl["u_csv"], env)
                sl["pr"], sl["lp"], sl["pos"] = pr_new, lp_new, 0
                all_done = False
            else:
                for other in slots:
                    if not other["done"]:
                        _kill_proc_group(other["pr"])
                _drain_logs()
                shutil.rmtree(log_dir, ignore_errors=True)
                raise SystemExit(f"❌ Сбой воркера #{sl['w_i']+1} на сервере #{shard_id+1} (код {rc})")

        if all_done:
            break

        if (time.time() - t0) > hard_timeout:
            for other in slots:
                if not other["done"]:
                    _kill_proc_group(other["pr"])
            _drain_logs()
            shutil.rmtree(log_dir, ignore_errors=True)
            raise SystemExit(
                f"❌ Превышен лимит времени шарда #{shard_id+1} ({hard_timeout:.0f}с) — передаём остаток в авто-досборку!"
            )

        time.sleep(0.35)

    _drain_logs()
    shutil.rmtree(log_dir, ignore_errors=True)



def _ensure_browser_once_in_parent():
    for cand in (
        os.environ.get("HP_SYSTEM_CHROME", "").strip(),
        "/usr/bin/google-chrome",
        "/usr/bin/google-chrome-stable",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
    ):
        if cand and os.path.exists(cand) and os.access(cand, os.X_OK):
            return
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            ep = p.chromium.executable_path
            if ep and os.path.exists(ep):
                return
    except Exception:
        pass
    print("  ⏳ Установка браузера Chromium (один раз перед пулом воркеров)...", flush=True)
    subprocess.run([sys.executable, "-m", "playwright", "install", "chromium"], check=True, timeout=120)


def main():
    if len(sys.argv) >= 7 and sys.argv[1] == "--worker-units":
        u_indices = [int(x) for x in sys.argv[6].split(",") if x.strip()]
        run_local_worker(
            sys.argv[2], sys.argv[3],
            int(sys.argv[4]), int(sys.argv[5]),
            u_indices,
        )
        return

    if len(sys.argv) >= 5 and sys.argv[1] == "--rescue-units":
        plan_dir = os.path.abspath(sys.argv[2])
        out_dir = os.path.abspath(sys.argv[3])
        os.makedirs(out_dir, exist_ok=True)
        u_indices = [int(x) for x in sys.argv[4].split(",") if x.strip()]
        pfx = sys.argv[5] if len(sys.argv) >= 6 else ""
        os.environ["HP_FILE_PREFIX"] = pfx
        with open(_locate_file(plan_dir, f"{pfx}meta.json"), "r", encoding="utf-8") as mf:
            meta = json.load(mf)
        all_u = meta["units"]
        cpu_cnt = os.cpu_count() or 4
        max_w = min(len(u_indices), max(1, min(4, cpu_cnt)))
        slices = _split_local_workers([int(all_u[i]["weight"]) for i in u_indices], max_w)
        batches = [u_indices[a:b] for (a, b) in slices]
        print(f"🛠️ [Авто-досборка Mux {pfx}] Дорендериваем {len(u_indices)} такт(ов) в {len(batches)} потока Chrome...", flush=True)
        _ensure_browser_once_in_parent()
        _supervise_unit_batches(plan_dir, out_dir, 99, batches, hard_timeout=540.0)
        return

    shard_id = int(sys.argv[1])
    plan_dir = os.path.abspath("_hp_plan")
    out_dir = os.path.abspath("_hp_shard_out")
    os.makedirs(out_dir, exist_ok=True)

    pfx = ""
    try:
        gmat_path = _locate_file(plan_dir, "global_matrix.json")
        with open(gmat_path, "r", encoding="utf-8") as gmf:
            gmat = json.load(gmf)
        g_entry = gmat["global_shards"][shard_id]
        pfx = str(g_entry.get("pfx", ""))
        u0, u1 = int(g_entry["u0"]), int(g_entry["u1"])
        os.environ["HP_FILE_PREFIX"] = pfx
        with open(_locate_file(plan_dir, f"{pfx}meta.json"), "r", encoding="utf-8") as mf:
            meta = json.load(mf)
    except FileNotFoundError:
        with open(_locate_file(plan_dir, "meta.json"), "r", encoding="utf-8") as mf:
            meta = json.load(mf)
        u0, u1 = meta["shards"][shard_id]
    shard_units = meta["units"][u0:u1]
    cpu_cnt = os.cpu_count() or 4
    max_local_workers = min(len(shard_units), max(1, min(4, cpu_cnt)))

    sub_slices = _split_local_workers([int(u["weight"]) for u in shard_units], max_local_workers)
    batches = [list(range(u0 + rel_a, u0 + rel_b)) for (rel_a, rel_b) in sub_slices]
    tot_f = sum(int(u["frames"]) for u in shard_units)
    t0 = time.time()
    print(
        f"🚀 [Сервер #{shard_id+1}/{len(meta['shards'])}] Рендер тактов [{u0}..{u1-1}] "
        f"({tot_f} кадр. | потоков Chrome: {len(batches)} | ядер CPU: {cpu_cnt})...",
        flush=True,
    )

    _ensure_browser_once_in_parent()
    _supervise_unit_batches(plan_dir, out_dir, shard_id, batches, hard_timeout=360.0)
    print(f"🔥 [Сервер #{shard_id+1}] Готов за {time.time() - t0:.1f}с!", flush=True)


if __name__ == "__main__":
    import tempfile
    main()
