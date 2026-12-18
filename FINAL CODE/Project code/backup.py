"""Best-effort copy of the runs folder to a Cloud Storage bucket.

Used when Google Drive is not available (for example in Colab Enterprise). Every command
prints BACKUP-ERROR and exits with code 1 on any problem, so the experiments never depend on it.

  python backup.py setup <part>          prints gs://<bucket>/part<part>/runs (creates the bucket if needed)
  python backup.py push runs <gs url>    uploads new or changed files
  python backup.py pull runs <gs url>    downloads files that are missing locally (to resume)
  python backup.py fetch <folder>        downloads the data and models copied into the bucket (hf/...)
"""
import json, os, sys


def client_and_project():
    import google.auth
    from google.cloud import storage
    creds, proj = google.auth.default()
    proj = (os.environ.get("WEBWM_PROJECT") or proj or os.environ.get("GOOGLE_CLOUD_PROJECT")
            or os.environ.get("GCLOUD_PROJECT") or os.environ.get("CLOUD_ML_PROJECT_ID"))
    return storage.Client(project=proj, credentials=creds), proj


def bucket_name(proj):
    if not proj:
        raise RuntimeError("no Google Cloud project found")
    return (proj.replace(":", "-").replace(".", "-") + "-webwm-results")[:63]


def fetch(dest):
    """Downloads everything under hf/ in the bucket: the data and model files copied there from Cloud Shell."""
    from concurrent.futures import ThreadPoolExecutor
    client, proj = client_and_project()
    name = bucket_name(proj)
    blobs = [b for b in client.list_blobs(name, prefix="hf/") if not b.name.endswith("/")]
    if not blobs:
        raise RuntimeError(f"nothing found under gs://{name}/hf/ : run the Cloud Shell step first")

    def one(b):
        p = os.path.join(dest, b.name[3:])
        if os.path.exists(p) and os.path.getsize(p) == b.size:
            return 0
        os.makedirs(os.path.dirname(p), exist_ok=True)
        b.download_to_filename(p)
        return b.size or 0
    with ThreadPoolExecutor(8) as ex:
        got = list(ex.map(one, blobs))
    return name, len(blobs), sum(got), sum(b.size or 0 for b in blobs)


def setup(part):
    client, proj = client_and_project()
    name = bucket_name(proj)
    if client.lookup_bucket(name) is None:
        client.create_bucket(name)
    return f"gs://{name}/part{part}/runs"


def split(url):
    name, prefix = url[5:].split("/", 1)
    return name, prefix.rstrip("/")


def push(local, url):
    client, _ = client_and_project()
    name, prefix = split(url)
    bucket = client.bucket(name)
    state_path = os.path.join(local, ".uploaded.json")
    state = json.load(open(state_path)) if os.path.exists(state_path) else {}
    n = 0
    for root, _, files in os.walk(local, followlinks=True):
        for f in files:
            if f == ".uploaded.json":
                continue
            p = os.path.join(root, f)
            rel = os.path.relpath(p, local)
            sig = f"{os.path.getsize(p)}-{int(os.path.getmtime(p))}"
            if state.get(rel) == sig:
                continue
            bucket.blob(f"{prefix}/{rel}").upload_from_filename(p)
            state[rel] = sig
            n += 1
    json.dump(state, open(state_path, "w"))
    return n


def pull(local, url):
    client, _ = client_and_project()
    name, prefix = split(url)
    n = 0
    for blob in client.list_blobs(name, prefix=prefix + "/"):
        rel = blob.name[len(prefix) + 1:]
        if not rel or rel.endswith("/"):
            continue
        p = os.path.join(local, rel)
        if os.path.exists(p):
            continue
        os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
        blob.download_to_filename(p)
        n += 1
    return n


if __name__ == "__main__":
    try:
        if sys.argv[1] == "setup":
            print(setup(sys.argv[2]))
        elif sys.argv[1] == "push":
            print(f"backed up {push(sys.argv[2], sys.argv[3])} files to {sys.argv[3]}")
        elif sys.argv[1] == "fetch":
            name, n, new, total = fetch(sys.argv[2])
            print(f"fetched {n} files ({total / 1e9:.1f} GB, {new / 1e9:.1f} GB new) from gs://{name}/hf into {sys.argv[2]}")
        elif sys.argv[1] == "pull":
            print(f"restored {pull(sys.argv[2], sys.argv[3])} earlier result files from {sys.argv[3]}")
    except Exception as e:
        print("BACKUP-ERROR:", type(e).__name__, str(e)[:300])
        sys.exit(1)
