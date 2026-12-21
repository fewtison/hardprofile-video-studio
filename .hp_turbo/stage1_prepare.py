import glob
import json
import os
import shutil
import subprocess
import sys
import zipfile


def _prune_eleven_cache(cache_dir: str, max_mb: int = 350, target_mb: int = 240):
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


def _rebalance_slices(weights: list, max_k: int) -> list:
    n = len(weights)
    if n == 0:
        return []
    k = max(1, min(max_k, n))
    if k == 1:
        return [[0, n]]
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
    slices = []
    cur_i = n
    for p in range(k, 0, -1):
        _, _, prev_i = dp[p][cur_i]
        slices.append([prev_i, cur_i])
        cur_i = prev_i
    slices.reverse()
    return slices


def main():
    root = os.path.abspath(".")
    plan_dir = os.path.join(root, "_hp_plan")
    audio_dir = os.path.join(root, "_hp_audio")

    for d in (plan_dir, audio_dir):
        if os.path.exists(d):
            shutil.rmtree(d)
    for old_m in glob.glob(".hp_prepared_ok*"):
        try:
            os.remove(old_m)
        except Exception:
            pass
    if os.path.exists(".hp_cache_dirty"):
        os.remove(".hp_cache_dirty")

    os.makedirs(plan_dir, exist_ok=True)
    os.makedirs(audio_dir, exist_ok=True)
    os.makedirs("eleven_cache", exist_ok=True)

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
        except Exception:
            pass

    if os.path.isfile("voice_sample.m4a") and not os.path.isfile("Голос.m4a"):
        shutil.copyfile("voice_sample.m4a", "Голос.m4a")

    job_scripts = sorted(glob.glob("active_job_*.py"))
    if not job_scripts and os.path.isfile("active_job.py"):
        job_scripts = ["active_job.py"]
    if not job_scripts:
        raise SystemExit("❌ Не найден ни один скрипт active_job*.py!")

    hp_turbo_dir = os.path.join(root, ".hp_turbo")
    colab_dir = os.path.join(root, ".colab_compat")
    for helper_fn in ("stage2_shard.py", "stage3_mux.py", "sitecustomize.py"):
        h_src = os.path.join(hp_turbo_dir, helper_fn)
        if os.path.isfile(h_src):
            shutil.copyfile(h_src, os.path.join(plan_dir, helper_fn))

    before_files = set(os.listdir("eleven_cache")) if os.path.isdir("eleven_cache") else set()

    is_multi = len(job_scripts) > 1
    job_prefixes = []
    job_metas = {}

    for j_idx, jf_name in enumerate(job_scripts):
        pfx = f"j{j_idx}_" if is_multi else ""
        tmp_p = os.path.join(root, f"_tmp_plan_{j_idx}")
        tmp_a = os.path.join(root, f"_tmp_audio_{j_idx}")
        marker_p = os.path.join(root, f".hp_prepared_ok_{j_idx}")
        for td in (tmp_p, tmp_a):
            if os.path.exists(td):
                shutil.rmtree(td)

        if is_multi:
            print(f"\n🎬 [ЗАДАЧА {j_idx+1}/{len(job_scripts)}] Озвучка и план ({jf_name})...", flush=True)

        env = os.environ.copy()
        old_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{hp_turbo_dir}:{colab_dir}" + (f":{old_pp}" if old_pp else "")
        env["HP_STAGE"] = "PREPARE"
        env["HP_PLAN_DIR"] = tmp_p
        env["HP_AUDIO_DIR"] = tmp_a
        env["HP_PREP_MARKER"] = marker_p

        rc = subprocess.call([sys.executable, "-u", jf_name], env=env)
        if rc != 0:
            raise SystemExit(rc)

        meta_src = os.path.join(tmp_p, "meta.json")
        if os.path.isfile(meta_src):
            for fn_p in ("meta.json", "render_job.json", "board.html"):
                src_f = os.path.join(tmp_p, fn_p)
                if os.path.isfile(src_f):
                    shutil.copyfile(src_f, os.path.join(plan_dir, f"{pfx}{fn_p}"))
            for fn_a in ("lesson_master.m4a", "lesson_master.wav"):
                src_a = os.path.join(tmp_a, fn_a)
                if os.path.isfile(src_a):
                    shutil.copyfile(src_a, os.path.join(audio_dir, f"{pfx}{fn_a}"))
            with open(os.path.join(plan_dir, f"{pfx}meta.json"), "r", encoding="utf-8") as mf:
                job_metas[pfx] = json.load(mf)
            job_prefixes.append(pfx)

        shutil.rmtree(tmp_p, ignore_errors=True)
        shutil.rmtree(tmp_a, ignore_errors=True)

    after_files = set(os.listdir("eleven_cache")) if os.path.isdir("eleven_cache") else set()
    if after_files - before_files:
        open(".hp_cache_dirty", "w", encoding="utf-8").write(str(len(after_files - before_files)))

    _prune_eleven_cache("eleven_cache")
    gh_out = os.environ.get("GITHUB_OUTPUT", "")

    if job_prefixes:
        max_total_shards = 16 if is_multi else 14
        tot_weight_all = sum(
            sum(int(u.get("weight", 100)) for u in job_metas[p]["units"])
            for p in job_prefixes
        ) or 1

        global_shards = []
        for p in job_prefixes:
            m_obj = job_metas[p]
            u_list = m_obj["units"]
            w_list = [int(u.get("weight", 100)) for u in u_list]
            if not is_multi:
                alloc_k = min(max_total_shards, len(u_list))
            else:
                share = sum(w_list) / float(tot_weight_all)
                alloc_k = max(2, min(len(u_list), int(round(max_total_shards * share))))
            slices = _rebalance_slices(w_list, alloc_k)
            m_obj["shards"] = slices
            with open(os.path.join(plan_dir, f"{p}meta.json"), "w", encoding="utf-8") as mf:
                json.dump(m_obj, mf, ensure_ascii=False, indent=2)
            for l_idx, (u0, u1) in enumerate(slices):
                global_shards.append({"pfx": p, "local_shard": l_idx, "u0": u0, "u1": u1})

        with open(os.path.join(plan_dir, "global_matrix.json"), "w", encoding="utf-8") as gmf:
            json.dump({"jobs": job_prefixes, "global_shards": global_shards}, gmf, ensure_ascii=False, indent=2)

        n_shards = len(global_shards)
        matrix_json = json.dumps({"shard": list(range(n_shards))}, separators=(",", ":"))
        names_str = ", ".join(job_metas[p]["out_name"] for p in job_prefixes)
        print(f"✅ Этап 1 готов ({len(job_prefixes)} видео: {names_str}) -> {n_shards} серверов ({n_shards * 4} ядер EPYC)!", flush=True)
        if gh_out:
            with open(gh_out, "a", encoding="utf-8") as gf:
                gf.write("mode=matrix\n")
                gf.write(f"shard_count={n_shards}\n")
                gf.write(f"matrix_json={matrix_json}\n")
    else:
        mp4s = [f for f in glob.glob("*.mp4") if os.path.getsize(f) > 10000]
        if not mp4s:
            raise SystemExit("❌ Сборка завершилась без плана матрицы и без готового .mp4 файла.")
        if gh_out:
            with open(gh_out, "a", encoding="utf-8") as gf:
                gf.write("mode=fallback_done\n")
                gf.write("shard_count=0\n")
                gf.write('matrix_json={"shard":[0]}\n')


if __name__ == "__main__":
    main()
