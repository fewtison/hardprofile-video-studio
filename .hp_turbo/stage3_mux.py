import concurrent.futures
import glob
import io
import json
import os
import subprocess
import sys
import time

try:
    from PIL import Image as _PIL_Image
except ImportError:
    _PIL_Image = None


def _index_all_files(root_dir: str) -> dict:
    idx = {}
    if not os.path.isdir(root_dir):
        return idx
    for r, _dirs, files in os.walk(root_dir):
        for fn in files:
            fp = os.path.abspath(os.path.join(r, fn))
            try:
                if os.path.getsize(fp) > 0:
                    idx[fn] = fp
            except OSError:
                pass
    return idx


def _ensure_playwright_python() -> str:
    try:
        import playwright  # noqa: F401
        return sys.executable
    except ImportError:
        pass
    cached_py = os.path.expanduser("~/.hp_studio_venv/bin/python")
    if os.path.isfile(cached_py):
        if subprocess.call([cached_py, "-c", "import playwright"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0:
            return cached_py
    venv_dir = os.path.expanduser("~/.hp_mux_pw_venv")
    v_py = os.path.join(venv_dir, "bin", "python")
    if not os.path.isfile(v_py):
        print("  ⚙️ [Mux Rescue] Подготовка окружения Playwright для досборки...", flush=True)
        candidates = sorted(glob.glob("/opt/hostedtoolcache/Python/3.1[123].*/x64/bin/python3"))
        base_py = candidates[-1] if candidates else sys.executable
        rc_v = subprocess.call([base_py, "-m", "venv", venv_dir], stdin=subprocess.DEVNULL, timeout=45)
        if rc_v != 0:
            subprocess.call(
                ["sudo", "apt-get", "-o", "Acquire::Retries=1", "-o", "Acquire::http::Timeout=10", "-o", "DPkg::Lock::Timeout=15", "update", "-qq"],
                stdin=subprocess.DEVNULL, timeout=40,
            )
            subprocess.call(
                ["sudo", "apt-get", "-o", "DPkg::Lock::Timeout=15", "install", "-y", "-qq", "python3-venv"],
                stdin=subprocess.DEVNULL, timeout=120,
            )
            subprocess.run([sys.executable, "-m", "venv", venv_dir], stdin=subprocess.DEVNULL, check=True, timeout=40)
        subprocess.run(
            [os.path.join(venv_dir, "bin", "pip"), "install", "-q", "--no-cache-dir", "--disable-pip-version-check", "--prefer-binary", "playwright>=1.49.0"],
            stdin=subprocess.DEVNULL,
            check=True,
            timeout=65,
        )
    return v_py


def _build_transition_clip(args):
    s_i, last_jpg, first_jpg, trans_frames, fps, out_clip = args
    if _PIL_Image is not None:
        im_a = _PIL_Image.open(last_jpg).convert("RGB")
        im_b = _PIL_Image.open(first_jpg).convert("RGB")
        if im_a.size != im_b.size:
            im_b = im_b.resize(im_a.size)
        cmd = [
            "ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-nostats",
            "-f", "image2pipe", "-vcodec", "mjpeg", "-framerate", str(fps), "-i", "-",
            "-c:v", "libx264", "-preset", "fast", "-tune", "stillimage", "-crf", "21",
            "-bf", "0",
            "-pix_fmt", "yuv420p", "-profile:v", "high", "-level:v", "4.1",
            "-r", str(fps), "-video_track_timescale", "15360",
            "-x264-params", "stitchable=1",
            out_clip,
        ]
        pr = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, close_fds=True)
        for tr_i in range(trans_frames):
            alpha = (tr_i + 1) / float(trans_frames + 1)
            s_alpha = alpha * alpha * (3.0 - 2.0 * alpha)
            blended = _PIL_Image.blend(im_a, im_b, s_alpha)
            buf = io.BytesIO()
            blended.save(buf, format="JPEG", quality=92)
            pr.stdin.write(buf.getvalue())
        pr.stdin.close()
        err = pr.stderr.read()
        pr.wait(timeout=25)
        if pr.returncode != 0:
            raise RuntimeError(f"Ошибка склейки перехода сцены {s_i}: {err.decode('utf-8', 'ignore')[-250:]}")
        return out_clip

    d = float(trans_frames + 1)
    u = f"((N+1)/{d:.1f})"
    s = f"({u}*{u}*(3-2*{u}))"
    expr = f"A*(1-{s})+B*{s}"
    in_dur = f"{(trans_frames + 2) / float(fps):.4f}"
    cmd = [
        "ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-nostats",
        "-loop", "1", "-framerate", str(fps), "-t", in_dur, "-i", last_jpg,
        "-loop", "1", "-framerate", str(fps), "-t", in_dur, "-i", first_jpg,
        "-filter_complex", f"[0:v]format=rgb24[a];[1:v]format=rgb24[b];[a][b]blend=all_expr='{expr}',format=yuv420p",
        "-frames:v", str(trans_frames),
        "-c:v", "libx264", "-preset", "fast", "-tune", "stillimage", "-crf", "21",
        "-bf", "0",
        "-pix_fmt", "yuv420p", "-profile:v", "high", "-level:v", "4.1",
        "-r", str(fps), "-video_track_timescale", "15360",
        "-x264-params", "stitchable=1",
        out_clip,
    ]
    res = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=30)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg transition blend error {s_i}: {res.stderr.decode('utf-8', 'ignore')[-1200:]}")
    return out_clip


def mux_segments_deadlock_free(concat_entries: list, audio_in: str, has_m4a: bool, work_dir: str, out_name: str):
    """
    Двухшаговое сведение MP4 без дедлока многопоточного ThreadQueue в FFmpeg 6.1 (Ubuntu 24.04):
      Шаг 1: однопоточный concat только видеодорожки (-f concat -> video_joined.mp4, 1 вход = 0 блокировок очередей).
      Шаг 2: сведение готового video_joined.mp4 + мастер-звука без -f concat и без -shortest,
             с увеличенным буфером -thread_queue_size 4096 и -max_interleave_delta 0 + жёстким таймаутом.
    """
    os.makedirs(work_dir, exist_ok=True)
    if len(concat_entries) == 1:
        joined_video = concat_entries[0]
        print(f"  [1/2] Видео состоит из 1 сегмента ({os.path.basename(joined_video)}), concat не требуется.", flush=True)
    else:
        concat_txt = os.path.join(work_dir, "concat_list.txt")
        with open(concat_txt, "w", encoding="utf-8") as cf:
            for p in concat_entries:
                safe_p = p.replace("'", "'\\''")
                cf.write(f"file '{safe_p}'\n")
        joined_video = os.path.join(work_dir, "_video_joined.mp4")
        print(f"  [1/2] Склейка {len(concat_entries)} видеосегментов -> _video_joined.mp4...", flush=True)
        res_v = subprocess.run(
            [
                "ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-nostats",
                "-f", "concat", "-safe", "0", "-i", concat_txt,
                "-c:v", "copy",
                joined_video,
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=120,
        )
        if res_v.returncode != 0 or not os.path.isfile(joined_video):
            err_msg = res_v.stderr.decode("utf-8", "ignore")[-600:]
            raise RuntimeError(f"FFmpeg video concat error: {err_msg}")

    audio_args = ["-c:a", "copy"] if has_m4a else ["-c:a", "aac", "-b:a", "160k"]
    print(f"  [2/2] Сведение видео и мастер-звука -> {out_name}...", flush=True)

    primary_cmd = [
        "ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-nostats",
        "-thread_queue_size", "4096", "-i", joined_video,
        "-thread_queue_size", "4096", "-i", audio_in,
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy",
        *audio_args,
        "-max_interleave_delta", "0",
        "-movflags", "+faststart",
        out_name,
    ]
    try:
        res_m = subprocess.run(
            primary_cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=120,
        )
        if res_m.returncode != 0 or not os.path.isfile(out_name) or os.path.getsize(out_name) < 4096:
            raise RuntimeError(res_m.stderr.decode("utf-8", "ignore")[-600:])
    except (subprocess.TimeoutExpired, RuntimeError) as exc:
        print(f"  ⚠️ Переключение на резервный двухпроходный муксер ({exc})...", flush=True)
        raw_mp4 = os.path.join(work_dir, f"_raw_{os.path.basename(out_name)}")
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-nostats",
                "-thread_queue_size", "8192", "-i", joined_video,
                "-thread_queue_size", "8192", "-i", audio_in,
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy",
                "-c:a", "aac", "-b:a", "160k",
                raw_mp4,
            ],
            stdin=subprocess.DEVNULL,
            check=True,
            timeout=120,
        )
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-nostats",
                "-i", raw_mp4, "-c", "copy", "-movflags", "+faststart", out_name,
            ],
            stdin=subprocess.DEVNULL,
            check=True,
            timeout=30,
        )


def _mux_one_job(pfx: str, file_map: dict, work_root: str, rescue_root: str):
    t0 = time.time()
    sub_tag = pfx.rstrip("_") or "single"
    work_dir = os.path.join(work_root, sub_tag)
    rescue_dir = os.path.join(rescue_root, sub_tag)
    os.makedirs(work_dir, exist_ok=True)

    meta_key = f"{pfx}meta.json"
    job_key = f"{pfx}render_job.json"
    for req in (meta_key, job_key):
        if req not in file_map:
            raise SystemExit(f"❌ В артефактах не найден {req}")

    m4a_key = f"{pfx}lesson_master.m4a"
    wav_key = f"{pfx}lesson_master.wav"
    has_m4a = m4a_key in file_map
    has_wav = wav_key in file_map
    if not has_m4a and not has_wav:
        raise SystemExit(f"❌ В артефактах не найден мастер-звук ({m4a_key} / {wav_key})")

    with open(file_map[meta_key], "r", encoding="utf-8") as mf:
        meta = json.load(mf)
    with open(file_map[job_key], "r", encoding="utf-8") as jf:
        job = json.load(jf)

    fps = int(meta["fps"])
    trans_frames = int(meta["transition_frames"])
    out_name = os.path.basename(meta["out_name"])
    scenes = job["scenes"]
    units = meta["units"]

    print(f"🎞 [Mux] Подготовка мастера {out_name} (сегментов: {len(units)}, переходы: {trans_frames} кадр.)...", flush=True)

    missing_u = []
    for u in units:
        u_idx = int(u["u_idx"])
        s_i = int(u["s_i"])
        a_i = int(u["a_i"])
        acts = scenes[s_i].get("actions", [])
        sk = f"{pfx}seg_u{u_idx:04d}.mp4"
        need = sk not in file_map
        if not need and trans_frames > 0:
            if a_i == 0 and f"{pfx}first_{s_i:02d}.jpg" not in file_map:
                need = True
            if acts and a_i == len(acts) - 1 and f"{pfx}last_{s_i:02d}.jpg" not in file_map:
                need = True
        if need:
            missing_u.append(u_idx)

    if missing_u:
        print(f"  🛠️ Обнаружены недосчитанные сегменты {missing_u} — запуск авто-досборки...", flush=True)
        if len(missing_u) > 36:
            raise SystemExit(f"❌ [{out_name}] Отсутствует слишком много сегментов ({len(missing_u)} из {len(units)}).")
        if "stage2_shard.py" not in file_map:
            raise SystemExit(f"❌ Отсутствуют сегменты {missing_u}, и не найден stage2_shard.py.")
        plan_dir = os.path.dirname(file_map[meta_key])
        os.makedirs(rescue_dir, exist_ok=True)
        pw_py = _ensure_playwright_python()
        u_csv = ",".join(str(x) for x in missing_u)
        cmd_r = [pw_py, "-u", file_map["stage2_shard.py"], "--rescue-units", plan_dir, rescue_dir, u_csv]
        if pfx:
            cmd_r.append(pfx)
        rc = subprocess.call(cmd_r, stdin=subprocess.DEVNULL, timeout=560)
        if rc != 0:
            raise SystemExit(f"❌ Авто-досборка сегментов {missing_u} для {out_name} завершилась с ошибкой ({rc}).")
        file_map.update(_index_all_files(rescue_dir))

    trans_tasks = []
    if trans_frames > 0 and len(scenes) > 1:
        for s_i in range(1, len(scenes)):
            lk = f"{pfx}last_{s_i-1:02d}.jpg"
            fk = f"{pfx}first_{s_i:02d}.jpg"
            if lk not in file_map or fk not in file_map:
                raise SystemExit(f"❌ Не найдены кадры перехода {lk} -> {fk}")
            out_tr = os.path.join(work_dir, f"trans_{s_i:02d}.mp4")
            trans_tasks.append((s_i, file_map[lk], file_map[fk], trans_frames, fps, out_tr))

    if trans_tasks:
        print(f"  ✨ Рендер {len(trans_tasks)} плавных переходов...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(trans_tasks))) as pool:
            list(pool.map(_build_transition_clip, trans_tasks))

    concat_entries = []
    u_idx = 0
    for s_i, sc in enumerate(scenes):
        acts = sc.get("actions", [])
        if not acts:
            continue
        if s_i > 0 and trans_frames > 0:
            concat_entries.append(os.path.join(work_dir, f"trans_{s_i:02d}.mp4"))
        for _a in acts:
            sk = f"{pfx}seg_u{u_idx:04d}.mp4"
            if sk not in file_map:
                raise SystemExit(f"❌ Отсутствует видеосегмент {sk}")
            concat_entries.append(file_map[sk])
            u_idx += 1

    audio_in = file_map[m4a_key] if has_m4a else file_map[wav_key]
    mux_segments_deadlock_free(concat_entries, audio_in, has_m4a, work_dir, out_name)

    mb = os.path.getsize(out_name) / (1024 * 1024)
    print(f"🔥 ФИНАЛЬНЫЙ МАСТЕР СОБРАН ЗА {time.time() - t0:.2f}с: {out_name} ({mb:.1f} МБ)", flush=True)


def main():
    dl_dir = os.path.abspath("_dl_all")
    work_root = os.path.abspath("_hp_mux_work")
    rescue_root = os.path.abspath("_hp_mux_rescue")
    os.makedirs(work_root, exist_ok=True)

    file_map = _index_all_files(dl_dir)
    print(f"📦 [Stage 3/3 Mux] Проиндексировано артефактов в _dl_all: {len(file_map)} файлов.", flush=True)
    if "global_matrix.json" in file_map:
        with open(file_map["global_matrix.json"], "r", encoding="utf-8") as gmf:
            prefixes = json.load(gmf).get("jobs") or [""]
    else:
        prefixes = [""]

    for pfx in prefixes:
        _mux_one_job(str(pfx), file_map, work_root, rescue_root)


if __name__ == "__main__":
    main()
