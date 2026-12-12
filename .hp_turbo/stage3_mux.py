import concurrent.futures
import io
import json
import os
import subprocess
import time
from PIL import Image

def _index_all_files(root_dir: str) -> dict:
    idx = {}
    for r, _dirs, files in os.walk(root_dir):
        for fn in files:
            idx[fn] = os.path.abspath(os.path.join(r, fn))
    return idx

def _build_transition_clip(args):
    s_i, last_jpg, first_jpg, trans_frames, fps, out_clip = args
    im_a = Image.open(last_jpg).convert("RGB")
    im_b = Image.open(first_jpg).convert("RGB")
    if im_a.size != im_b.size:
        im_b = im_b.resize(im_a.size, Image.Resampling.BILINEAR)

    cmd = [
        "ffmpeg", "-y",
        "-f", "image2pipe", "-vcodec", "mjpeg", "-framerate", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "superfast", "-crf", "18",
        "-bf", "0",
        "-pix_fmt", "yuv420p", "-profile:v", "high", "-level:v", "4.1",
        "-r", str(fps), "-video_track_timescale", "15360",
        "-x264-params", "stitchable=1",
        out_clip,
    ]
    pr = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    for tr_i in range(trans_frames):
        alpha = (tr_i + 1) / float(trans_frames + 1)
        s_alpha = alpha * alpha * (3.0 - 2.0 * alpha)
        blended = Image.blend(im_a, im_b, s_alpha)
        buf = io.BytesIO()
        blended.save(buf, format="JPEG", quality=94)
        pr.stdin.write(buf.getvalue())
    pr.stdin.close()
    err = pr.stderr.read()
    pr.wait()
    if pr.returncode != 0:
        raise RuntimeError(f"Ошибка склейки перехода сцены {s_i}: {err.decode('utf-8', 'ignore')[-250:]}")
    return out_clip

def main():
    t0 = time.time()
    dl_dir = os.path.abspath("_dl_all")
    work_dir = os.path.abspath("_hp_mux_work")
    os.makedirs(work_dir, exist_ok=True)

    file_map = _index_all_files(dl_dir)
    for req in ("meta.json", "render_job.json", "lesson_master.wav"):
        if req not in file_map:
            raise SystemExit(f"❌ В скачанных артефактах не найден файл {req}")

    with open(file_map["meta.json"], "r", encoding="utf-8") as mf:
        meta = json.load(mf)
    with open(file_map["render_job.json"], "r", encoding="utf-8") as jf:
        job = json.load(jf)

    fps = int(meta["fps"])
    trans_frames = int(meta["transition_frames"])
    out_name = os.path.basename(meta["out_name"])
    scenes = job["scenes"]
    master_wav = file_map["lesson_master.wav"]

    trans_tasks = []
    if trans_frames > 0 and len(scenes) > 1:
        for s_i in range(1, len(scenes)):
            lk = f"last_{s_i-1:02d}.jpg"
            fk = f"first_{s_i:02d}.jpg"
            if lk not in file_map or fk not in file_map:
                raise SystemExit(f"❌ Не найдены граничные кадры перехода {lk} -> {fk}")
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
            sk = f"seg_u{u_idx:04d}.mp4"
            if sk not in file_map:
                raise SystemExit(f"❌ Отсутствует видеосегмент {sk}")
            concat_entries.append(file_map[sk])
            u_idx += 1

    concat_txt = os.path.join(work_dir, "concat_list.txt")
    with open(concat_txt, "w", encoding="utf-8") as cf:
        for p in concat_entries:
            safe_p = p.replace("'", "'\\''")
            cf.write(f"file '{safe_p}'\n")

    subprocess.run([
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0", "-i", concat_txt,
        "-i", master_wav,
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "256k",
        "-shortest", "-movflags", "+faststart",
        out_name,
    ], check=True)

    mb = os.path.getsize(out_name) / (1024 * 1024)
    print(f"🔥 ФИНАЛЬНЫЙ МАСТЕР СОБРАН ЗА {time.time() - t0:.1f}с: {out_name} ({mb:.1f} МБ)", flush=True)

if __name__ == "__main__":
    main()
