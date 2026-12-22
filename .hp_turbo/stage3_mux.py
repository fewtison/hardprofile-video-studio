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
    for r, _dirs, files in os.walk(root_dir):
        for fn in files:
            fp = os.path.abspath(os.path.join(r, fn))
            if os.path.getsize(fp) > 0:
                idx[fn] = fp
    return idx


def _ensure_playwright_python() -> str:
    try:
        import playwright  # noqa: F401
        return sys.executable
    except ImportError:
        pass
    venv_dir = os.path.expanduser("~/.hp_mux_pw_venv")
    v_py = os.path.join(venv_dir, "bin", "python")
    if not os.path.isfile(v_py):
        candidates = sorted(glob.glob("/opt/hostedtoolcache/Python/3.1[123].*/x64/bin/python3"))
        base_py = candidates[-1] if candidates else sys.executable
        rc_v = subprocess.call([base_py, "-m", "venv", venv_dir])
        if rc_v != 0:
            subprocess.call(["sudo", "apt-get", "update", "-qq"])
            subprocess.call(["sudo", "apt-get", "install", "-y", "-qq", "python3-venv"])
            subprocess.run([sys.executable, "-m", "venv", venv_dir], check=True, timeout=40)
        subprocess.run(
            [os.path.join(venv_dir, "bin", "pip"), "install", "-q", "--no-cache-dir", "--disable-pip-version-check", "--prefer-binary", "playwright>=1.49.0"],
            check=True,
            timeout=60,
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
            "ffmpeg", "-y", "-loglevel", "error", "-nostats",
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
        pr.wait(timeout=20)
        if pr.returncode != 0:
            raise RuntimeError(f"Ошибка склейки перехода сцены {s_i}: {err.decode('utf-8', 'ignore')[-250:]}")
        return out_clip

    d = float(trans_frames + 1)
    u = f"((N+1)/{d:.1f})"
    s = f"({u}*{u}*(3-2*{u}))"
    expr = f"A*(1-{s})+B*{s}"
    in_dur = f"{(trans_frames + 2) / float(fps):.4f}"
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-nostats",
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
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=25)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg transition blend error {s_i}: {res.stderr.decode('utf-8', 'ignore')[-1200:]}")
    return out_clip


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

    missing_u = []
    for u in units:
        u_idx = int(u["u_idx"])
        s_i = int(u["s_i"])
        a_i = int(u["a_i"])
        acts = scenes[s_i].get("actions", [])
        sk = f"{pfx}seg_u{u_idx:04d}.mp4"
        need = sk not in file_map
        if not need and a_i == 0 and f"{pfx}first_{s_i:02d}.jpg" not in file_map:
            need = True
        if not need and acts and a_i == len(acts) - 1 and f"{pfx}last_{s_i:02d}.jpg" not in file_map:
            need = True
        if need:
            missing_u.append(u_idx)

    if missing_u:
        if len(missing_u) > 18:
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
        rc = subprocess.call(cmd_r, stdin=subprocess.DEVNULL)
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

    concat_txt = os.path.join(work_dir, "concat_list.txt")
    with open(concat_txt, "w", encoding="utf-8") as cf:
        for p in concat_entries:
            safe_p = p.replace("'", "'\\''")
            cf.write(f"file '{safe_p}'\n")

    if has_m4a:
        audio_in = file_map[m4a_key]
        audio_args = ["-c:a", "copy"]
    else:
        audio_in = file_map[wav_key]
        audio_args = ["-c:a", "aac", "-b:a", "160k"]

    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-nostats",
        "-f", "concat", "-safe", "0", "-i", concat_txt,
        "-i", audio_in,
        "-c:v", "copy",
        *audio_args,
        "-shortest", "-movflags", "+faststart",
        out_name,
    ], check=True)

    mb = os.path.getsize(out_name) / (1024 * 1024)
    print(f"🔥 ФИНАЛЬНЫЙ МАСТЕР СОБРАН ЗА {time.time() - t0:.2f}с: {out_name} ({mb:.1f} МБ)", flush=True)


def main():
    dl_dir = os.path.abspath("_dl_all")
    work_root = os.path.abspath("_hp_mux_work")
    rescue_root = os.path.abspath("_hp_mux_rescue")
    os.makedirs(work_root, exist_ok=True)

    file_map = _index_all_files(dl_dir)
    if "global_matrix.json" in file_map:
        with open(file_map["global_matrix.json"], "r", encoding="utf-8") as gmf:
            prefixes = json.load(gmf).get("jobs") or [""]
    else:
        prefixes = [""]

    for pfx in prefixes:
        _mux_one_job(str(pfx), file_map, work_root, rescue_root)


if __name__ == "__main__":
    main()
