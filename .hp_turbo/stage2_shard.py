import base64
import json
import os
import pathlib
import shutil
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

def run_local_worker(plan_dir: str, out_dir: str, shard_id: int, worker_id: int, u_start: int, u_end: int):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    try:
        import sitecustomize as _sc  # noqa: F401
    except Exception:
        pass

    from playwright.sync_api import sync_playwright

    with open(_locate_file(plan_dir, "meta.json"), "r", encoding="utf-8") as mf:
        meta = json.load(mf)
    with open(_locate_file(plan_dir, "render_job.json"), "r", encoding="utf-8") as jf:
        job = json.load(jf)

    fps = int(meta["fps"])
    total_acts = int(meta["total_acts"])
    units = meta["units"][u_start:u_end]
    scenes = job["scenes"]
    action_meta = job["action_meta"]

    act_offsets = [0]
    frame_offsets = [0]
    for s_i, sc in enumerate(scenes):
        n_spoken = 0 if str(sc.get("type", "")).endswith("_bumper") else len(sc.get("actions", []))
        act_offsets.append(act_offsets[-1] + n_spoken)
        frame_offsets.append(frame_offsets[-1] + sum(int(m["frames"]) for m in action_meta[s_i]))

    board_path = os.path.abspath(_locate_file(plan_dir, "board.html"))
    board_url = pathlib.Path(board_path).as_uri()

    x264_cmd_base = [
        "ffmpeg", "-y",
        "-f", "image2pipe", "-vcodec", "mjpeg", "-framerate", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "superfast", "-crf", "18",
        "-bf", "0",
        "-pix_fmt", "yuv420p", "-profile:v", "high", "-level:v", "4.1",
        "-r", str(fps), "-video_track_timescale", "15360",
        "-x264-params", "stitchable=1",
    ]

    launch_args = [
        "--no-sandbox",
        "--disable-setuid-sandbox",
        "--disable-dev-shm-usage",
        "--disable-background-timer-throttling",
        "--disable-backgrounding-occluded-windows",
        "--disable-renderer-backgrounding",
        "--allow-file-access-from-files",
        "--window-size=1920,1080",
        "--hide-scrollbars",
        "--mute-audio",
    ]

    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(args=launch_args)
        except Exception:
            subprocess.run([sys.executable, "-m", "playwright", "install", "chromium"], check=True)
            if shutil.which("sudo"):
                subprocess.run(["sudo", sys.executable, "-m", "playwright", "install-deps", "chromium"], check=False)
            browser = p.chromium.launch(args=launch_args)

        page = browser.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
        for attempt in range(3):
            try:
                page.goto(board_url, wait_until="domcontentloaded", timeout=45000)
                page.wait_for_function("window.__BOARD_READY__ === true", timeout=45000)
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(1.0)

        cdp = None
        cdp_mode = 0  # 0=verify_first_frame, 1=fast_cdp_verified, -1=playwright_fallback
        try:
            cdp = page.context.new_cdp_session(page)
        except Exception:
            cdp_mode = -1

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
                        if _jpeg_dimensions(raw) != (1920, 1080):
                            cdp_mode = -1
                            return page.screenshot(type="jpeg", quality=qual)
                        cdp_mode = 1
                    return raw
                except Exception:
                    cdp_mode = -1
            return page.screenshot(type="jpeg", quality=qual)

        cur_scene_idx = None

        for u in units:
            u_idx = int(u["u_idx"])
            s_i = int(u["s_i"])
            a_i = int(u["a_i"])
            sc = scenes[s_i]
            acts = sc.get("actions", [])
            if not acts:
                continue
            is_bumper = str(sc.get("type", "")).endswith("_bumper")

            if cur_scene_idx != s_i:
                pct0 = 100.0 if sc.get("type") == "outro_bumper" else (act_offsets[s_i] / max(1, total_acts)) * 100.0
                page.evaluate("([sc, pct]) => window.initScene(sc, pct)", [sc, pct0])
                cur_scene_idx = s_i

                if a_i > 0:
                    ff_done_a = act_offsets[s_i]
                    ff_gf = frame_offsets[s_i]
                    for prev_a in range(a_i):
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

            page.evaluate("([a, pct]) => window.prepareAction(a, pct)", [act_payload, pct])
            bounds = page.evaluate("() => window.auditViewportBounds()")
            if bounds.get("maxBottom", 0) > 1076 and not is_bumper:
                raise RuntimeError(f"Выход за нижнюю границу 1080p: {bounds['maxBottom']}px (сцена {s_i+1}, шаг {a_i+1})!")

            seg_path = os.path.join(out_dir, f"seg_u{u_idx:04d}.mp4")
            ff_proc = subprocess.Popen(
                x264_cmd_base + [seg_path],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )

            last_still = None
            for f_i in range(active_f):
                global_f += 1
                prog = (f_i + 1) / float(active_f)
                e_val = energies[f_i] if f_i < len(energies) else 0.0
                page.evaluate(
                    "([pr, ev, gf]) => { window.setVoiceEnergy(ev, gf); window.setActionProgress(pr); }",
                    [prog, e_val, global_f],
                )
                jpg_bytes = grab_jpeg(94)
                if a_i == 0 and f_i == 0:
                    with open(os.path.join(out_dir, f"first_{s_i:02d}.jpg"), "wb") as fj:
                        fj.write(jpg_bytes)
                last_still = jpg_bytes
                ff_proc.stdin.write(jpg_bytes)

            tail_frames = total_f - active_f
            decay_n = min(4, max(0, tail_frames))
            for _ in range(decay_n):
                global_f += 1
                page.evaluate(
                    "([gf]) => { window.setVoiceEnergy(0.0, gf); window.setActionProgress(1.0); }",
                    [global_f],
                )
                last_still = grab_jpeg(95)
                ff_proc.stdin.write(last_still)

            rem_still = tail_frames - decay_n
            if rem_still > 0:
                page.evaluate(
                    "([gf]) => { window.setVoiceEnergy(0.0, gf); window.setActionProgress(1.0); }",
                    [global_f + 1],
                )
                last_still = grab_jpeg(96)
                for _ in range(rem_still):
                    global_f += 1
                    ff_proc.stdin.write(last_still)

            if a_i == len(acts) - 1 and last_still is not None:
                with open(os.path.join(out_dir, f"last_{s_i:02d}.jpg"), "wb") as lj:
                    lj.write(last_still)

            ff_proc.stdin.close()
            err_out = ff_proc.stderr.read()
            ff_proc.wait()
            if ff_proc.returncode != 0:
                raise RuntimeError(f"FFmpeg x264 error on seg_u{u_idx:04d}: {err_out.decode('utf-8', 'ignore')[-300:]}")

            lbl = sc.get("type", "SCENE").upper() if is_bumper else f"Такт {done_a:02d}/{total_acts}"
            print(f"  ✓ [Сервер #{shard_id+1} • Ядро {worker_id+1}] Сцена {s_i+1} • {lbl} ({total_f} кадр.)", flush=True)

        browser.close()

def main():
    if len(sys.argv) >= 8 and sys.argv[1] == "--worker":
        run_local_worker(
            sys.argv[2], sys.argv[3],
            int(sys.argv[4]), int(sys.argv[5]),
            int(sys.argv[6]), int(sys.argv[7]),
        )
        return

    shard_id = int(sys.argv[1])
    plan_dir = os.path.abspath("_hp_plan")
    out_dir = os.path.abspath("_hp_shard_out")
    os.makedirs(out_dir, exist_ok=True)

    with open(_locate_file(plan_dir, "meta.json"), "r", encoding="utf-8") as mf:
        meta = json.load(mf)

    u0, u1 = meta["shards"][shard_id]
    shard_units = meta["units"][u0:u1]
    cpu_cnt = os.cpu_count() or 4
    max_local_workers = min(len(shard_units), max(1, min(4, cpu_cnt)))

    sub_slices = _split_local_workers([int(u["weight"]) for u in shard_units], max_local_workers)
    tot_f = sum(int(u["frames"]) for u in shard_units)
    t0 = time.time()
    print(
        f"🚀 [Сервер #{shard_id+1}/{len(meta['shards'])}] Рендер тактов [{u0}..{u1-1}] "
        f"({tot_f} кадр. | потоков Chrome: {len(sub_slices)} | ядер CPU: {cpu_cnt})...",
        flush=True,
    )

    script_dir = os.path.dirname(os.path.abspath(__file__))
    env = os.environ.copy()
    old_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{script_dir}:{old_pp}" if old_pp else script_dir

    procs = []
    threads = []
    def _pump(pipe):
        for ln in pipe:
            print(ln, end="", flush=True)

    for w_i, (rel_a, rel_b) in enumerate(sub_slices):
        pr = subprocess.Popen(
            [
                sys.executable, "-u", os.path.abspath(__file__),
                "--worker", plan_dir, out_dir,
                str(shard_id), str(w_i),
                str(u0 + rel_a), str(u0 + rel_b),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
        procs.append(pr)
        th = threading.Thread(target=_pump, args=(pr.stdout,), daemon=True)
        th.start()
        threads.append(th)

    for pr in procs:
        pr.wait()
    for th in threads:
        th.join(timeout=2.0)

    for w_i, pr in enumerate(procs):
        if pr.returncode != 0:
            raise SystemExit(f"❌ Сбой воркера #{w_i+1} на сервере #{shard_id+1} (код {pr.returncode})")

    print(f"🔥 [Сервер #{shard_id+1}] Готов за {time.time() - t0:.1f}с!", flush=True)

if __name__ == "__main__":
    main()
