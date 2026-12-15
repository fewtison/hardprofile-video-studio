import glob
import json
import os
import shutil
import subprocess
import sys
import zipfile


def _prune_audio_cache(cache_dir: str, max_mb: int = 350, target_mb: int = 240):
    if not os.path.isdir(cache_dir):
        return
    entries = []
    total_b = 0
    for fn in os.listdir(cache_dir):
        fp = os.path.join(cache_dir, fn)
        if not os.path.isfile(fp) or fn.startswith("voice_id_"):
            continue
        sz = os.path.getsize(fp)
        total_b += sz
        entries.append((os.path.getmtime(fp), sz, fp))
    if total_b <= max_mb * 1024 * 1024:
        return
    entries.sort(key=lambda x: x[0])
    target_b = target_mb * 1024 * 1024
    for _mt, sz, fp in entries:
        if total_b <= target_b:
            break
        try:
            os.remove(fp)
            total_b -= sz
        except Exception:
            pass


def main():
    root = os.path.abspath(".")
    plan_dir = os.path.join(root, "_hp_plan")
    audio_dir = os.path.join(root, "_hp_audio")
    marker_path = os.path.join(root, ".hp_prepared_ok")

    for d in (plan_dir, audio_dir):
        if os.path.exists(d):
            shutil.rmtree(d)
    if os.path.exists(marker_path):
        os.remove(marker_path)

    os.makedirs("eleven_cache", exist_ok=True)
    baritone_marker = os.path.join("eleven_cache", ".baritone_v42_ok")
    if os.environ.get("RUNPOD_ENDPOINT_ID", "").strip() and not os.path.isfile(baritone_marker):
        for old_fn in os.listdir("eleven_cache"):
            old_fp = os.path.join("eleven_cache", old_fn)
            if os.path.isfile(old_fp):
                try:
                    os.remove(old_fp)
                except Exception:
                    pass
        with open(baritone_marker, "w", encoding="utf-8") as bmf:
            bmf.write("v4.2_baritone_locked")
        print("  🧹 Очищен старый кэш озвучки v4.1 (переход на чистый баритон v4.2).", flush=True)

    rp_ep = os.environ.get("RUNPOD_ENDPOINT_ID", "").strip()
    rp_key = os.environ.get("RUNPOD_API_KEY", "").strip()
    use_qwen = bool(rp_ep and rp_key)

    # Only import old eleven_cache*.zip archives when NOT using Qwen3 so voices never mix!
    if not use_qwen:
        for zname in sorted(glob.glob("eleven_cache*.zip")):
            try:
                with zipfile.ZipFile(zname, "r") as zf:
                    for member in zf.namelist():
                        if member.endswith("/"):
                            continue
                        base_m = os.path.basename(member)
                        if not base_m:
                            continue
                        dest_p = os.path.join("eleven_cache", base_m)
                        if not os.path.exists(dest_p):
                            with zf.open(member) as src_f, open(dest_p, "wb") as dst_f:
                                shutil.copyfileobj(src_f, dst_f)
                print(f"  ✓ Подхвачен архив кэша озвучки: {zname}", flush=True)
            except Exception as exc:
                print(f"  ⚠️ Пропуск архива {zname}: {exc}", flush=True)

    if os.path.isfile("voice_sample.m4a") and not os.path.isfile("Голос.m4a"):
        shutil.copyfile("voice_sample.m4a", "Голос.m4a")
    elif use_qwen and not os.path.isfile("Голос.m4a"):
        # В режиме RunPod эталон уже запечён в Docker-контейнер — создаём маркер совместимости
        with open("Голос.m4a", "wb") as vf:
            vf.write(b"RUNPOD_QWEN3_BAKED_VOICE_CLONE")

    env = os.environ.copy()
    hp_turbo_dir = os.path.join(root, ".hp_turbo")
    colab_dir = os.path.join(root, ".colab_compat")
    old_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{hp_turbo_dir}:{colab_dir}" + (f":{old_pp}" if old_pp else "")
    env["HP_STAGE"] = "PREPARE"
    env["HP_PLAN_DIR"] = plan_dir
    env["HP_AUDIO_DIR"] = audio_dir
    env["HP_PREP_MARKER"] = marker_path

    if use_qwen:
        # Гарантируем, что скрипт урока войдёт в ветку Studio TTS v16.2 и перенаправится на RunPod Qwen3-TTS
        env["ELEVENLABS_API_KEY"] = "sk_runpod_qwen3_proxy_active"
        print(f"🚀 [ENGINE v4] Активен RunPod Serverless Qwen3-TTS + Ru-Stress-CF (Endpoint: {rp_ep})", flush=True)
    else:
        print("🎙 [ENGINE v4] Режим совместимости: ElevenLabs API (RunPod secrets не заданы).", flush=True)

    rc = subprocess.call([sys.executable, "-u", "active_job.py"], env=env)
    if rc != 0:
        raise SystemExit(rc)

    _prune_audio_cache("eleven_cache")

    meta_file = os.path.join(plan_dir, "meta.json")
    gh_out = os.environ.get("GITHUB_OUTPUT", "")

    if os.path.isfile(meta_file):
        with open(meta_file, "r", encoding="utf-8") as mf:
            meta = json.load(mf)
        n_shards = len(meta["shards"])
        matrix_json = json.dumps({"shard": list(range(n_shards))}, separators=(",", ":"))
        print(f"✅ Этап 1 готов: матрица из {n_shards} серверов ({n_shards * 4} ядер AMD EPYC).", flush=True)
        if gh_out:
            with open(gh_out, "a", encoding="utf-8") as gf:
                gf.write("mode=matrix\n")
                gf.write(f"shard_count={n_shards}\n")
                gf.write(f"matrix_json={matrix_json}\n")
    else:
        mp4s = [f for f in glob.glob("*.mp4") if os.path.getsize(f) > 10000]
        if not mp4s:
            raise SystemExit("❌ Сборка завершилась без плана матрицы и без готового .mp4 файла.")
        print(f"✅ Этап 1 собрал финальный видеофайл напрямую: {mp4s[0]}", flush=True)
        if gh_out:
            with open(gh_out, "a", encoding="utf-8") as gf:
                gf.write("mode=fallback_done\n")
                gf.write("shard_count=0\n")
                gf.write('matrix_json={"shard":[0]}\n')


if __name__ == "__main__":
    main()
