#!/usr/bin/env python3
"""Recursive Drive folder downloader via hatch_gws_cli. Resumable, parallel."""
import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed

CLI = "/opt/hatch/bin/hatch_gws_cli"
BASE = os.path.expanduser("~/workspace/colab/hf_journal/data")
FOLDER = "application/vnd.google-apps.folder"

def cli_list(folder_id):
    files, token = [], None
    while True:
        params = {"q": f"'{folder_id}' in parents and trashed=false",
                  "pageSize": 1000, "fields": "nextPageToken,files(id,name,mimeType,size)"}
        if token: params["pageToken"] = token
        out = subprocess.run([CLI, "drive", "files", "list", "--params", json.dumps(params)],
                             capture_output=True, text=True, timeout=120)
        if "connector_rate_limited" in out.stdout + out.stderr:
            raise RuntimeError("RATE_LIMITED: " + out.stdout[:500])
        if out.returncode != 0:
            raise RuntimeError(f"list failed {folder_id}: {out.stdout[:300]} {out.stderr[:300]}")
        d = json.loads(out.stdout)
        files += d.get("files", [])
        token = d.get("nextPageToken")
        if not token: break
    return files

def walk(folder_id, rel, jobs, manifest):
    for f in cli_list(folder_id):
        r = os.path.join(rel, f["name"]) if rel else f["name"]
        if f["mimeType"] == FOLDER:
            if f["name"] == ".cache": continue
            walk(f["id"], r, jobs, manifest)
        else:
            jobs.append((f["id"], r, int(f.get("size") or 0)))
            manifest.append({"id": f["id"], "path": r, "size": int(f.get("size") or 0)})

def download(job, dest_root):
    fid, rel, size = job
    dest = os.path.join(dest_root, rel)
    if os.path.exists(dest) and size and os.path.getsize(dest) == size:
        return rel, "skip"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    for attempt in range(2):
        out = subprocess.run([CLI, "drive", "files", "get",
                              "--params", json.dumps({"fileId": fid, "alt": "media"}),
                              "--output", dest], capture_output=True, text=True, timeout=300)
        if "connector_rate_limited" in out.stdout + out.stderr:
            return rel, "RATE_LIMITED"
        if out.returncode == 0 and os.path.exists(dest) and (not size or os.path.getsize(dest) == size):
            return rel, "ok"
        time.sleep(2)
    return rel, f"FAIL rc={out.returncode} {out.stdout[:200]} {out.stderr[:200]}"

def main():
    # args: folder_id dest_name [only_names_csv]
    folder_id, dest_name = sys.argv[1], sys.argv[2]
    only = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else None
    dest_root = os.path.join(BASE, dest_name)
    os.makedirs(dest_root, exist_ok=True)
    jobs, manifest = [], []
    walk(folder_id, "", jobs, manifest)
    if only:
        jobs = [j for j in jobs if os.path.basename(j[1]) in only]
    with open(os.path.join(dest_root, "_manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    print(f"{dest_name}: {len(jobs)} files to fetch, {sum(j[2] for j in jobs)/1e6:.1f} MB", flush=True)
    done = {"ok": 0, "skip": 0, "fail": 0}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(download, j, dest_root): j for j in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            rel, status = fut.result()
            if status == "RATE_LIMITED":
                print("RATE_LIMITED hit, stopping", flush=True)
                for f2 in futs: f2.cancel()
                sys.exit(3)
            done["ok" if status == "ok" else "skip" if status == "skip" else "fail"] += 1
            if status not in ("ok", "skip"):
                print(" ", rel, status, flush=True)
            if i % 200 == 0:
                print(f"  {i}/{len(jobs)} {done}", flush=True)
    print(f"{dest_name} done: {done}", flush=True)

if __name__ == "__main__":
    main()
