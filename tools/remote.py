"""Run the slow commands on another Linux computer over SSH. This computer keeps the real copy of everything.

Each remote command: send changed code and character files, run there, fetch out/. The bulky work/ files and the GNM
models stay there; "kit.py remote fetch NAME --all" copies work/ here too. The job keeps going if the connection drops
or this computer sleeps; give the same command again to pick it up.
Settings are in .remote.json (git-ignored): {"host": "user@address", "folder": "/absolute/path", "memory": "7G"}
"""
import json, os, shlex, subprocess, sys, tarfile, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); CONFIG = os.path.join(ROOT, ".remote.json"); MARK = "\n@@kit "
SKIP = (".pkl", ".part", ".pyc")          # pickles are only used inside the fit stage
SCAN = """import json,os,sys
o={}
for top in sys.argv[1:]:
  for d,_,fs in ([(os.path.dirname(top) or '.',0,[os.path.basename(top)])] if os.path.isfile(top) else os.walk(top)):
    if '__pycache__' in d or '_native' in d:continue
    for f in fs:
      p=os.path.join(d,f).replace(os.sep,'/');s=os.stat(p);o[p[2:] if p.startswith('./') else p]=[s.st_size,int(s.st_mtime)]
print(json.dumps(o))"""
CODE = ["kit.py", "requirements.txt", "pipeline", "tools"]


def config():
    if not os.path.exists(CONFIG): sys.exit('No .remote.json. Create it with: {"host": "user@address", "folder": "/absolute/path", "memory": "7G"}')
    return json.load(open(CONFIG, encoding="utf-8"))


def ssh(command, **kw):
    return subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15", config()["host"], command], **kw)


def ask(command, **kw):
    p = ssh(command, stdout=subprocess.PIPE, **kw)
    if p.returncode: sys.exit(f"Remote command failed ({p.returncode}): {command[:120]}")
    return p.stdout


def scan(tops):
    local = json.loads(subprocess.run([sys.executable, "-c", SCAN, *tops], cwd=ROOT, stdout=subprocess.PIPE, check=True).stdout)
    remote = json.loads(ask(f"cd {shlex.quote(config()['folder'])} && python3 -c {shlex.quote(SCAN)} {shlex.join(tops)}"))
    keep = lambda m: {k: v for k, v in m.items() if not k.endswith(SKIP)}
    return keep(local), keep(remote)


def size(files, table): return f"{len(files)} files, {sum(table[f][0] for f in files) / 1e6:.1f} MB"


def push(name):
    """Code, images and settings always come from here. In work/ and out/ the newer copy wins."""
    char = f"characters/{name}"; made = (char + "/work/", char + "/out/"); here, there = scan(CODE + [char])
    send = [f for f, s in here.items() if f not in there or (s[1] > there[f][1] if f.startswith(made) else s != there[f])]
    stale = [f for f in there if f not in here and f.startswith(("pipeline/", "tools/"))]
    folder = shlex.quote(config()["folder"])
    if stale: ask(f"cd {folder} && rm -f -- {shlex.join(stale)}")
    if not send: return
    print("sending", size(send, here), flush=True)
    # unpack to one side first, so a broken transfer can't leave half a file
    p = subprocess.Popen(["ssh", "-o", "BatchMode=yes", config()["host"], f"cd {folder} && rm -rf .incoming && mkdir .incoming && tar -xf - -C .incoming && cp -a .incoming/. . && rm -rf .incoming"], stdin=subprocess.PIPE)
    with tarfile.open(fileobj=p.stdin, mode="w|", format=tarfile.GNU_FORMAT) as t:
        for f in send:
            i = t.gettarinfo(os.path.join(ROOT, f), f); i.mtime = here[f][1]; i.uid = i.gid = 0; i.uname = i.gname = ""; i.mode = 0o644
            with open(os.path.join(ROOT, f), "rb") as h: t.addfile(i, h)
    p.stdin.close()
    if p.wait(): sys.exit("Sending files failed")


def fetch(name, everything=False):
    """Copy back results that are new or newer over there: out/, or work/ as well."""
    char = f"characters/{name}"; here, there = scan([char])
    get = [f for f, s in there.items() if f.startswith((char + "/out/", char + "/work/") if everything else char + "/out/") and (f not in here or s[1] > here[f][1])]
    if not get: return print("results are up to date")
    print("fetching", size(get, there), flush=True); t0 = time.time()
    p = subprocess.Popen(["ssh", "-o", "BatchMode=yes", config()["host"], f"cd {shlex.quote(config()['folder'])} && tar -cf - --null -T -"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    p.stdin.write(b"\0".join(f.encode() for f in get)); p.stdin.close(); want = set(get)
    with tarfile.open(fileobj=p.stdout, mode="r|") as t:
        for m in t:
            if m.name not in want or not m.isfile(): continue
            path = os.path.join(ROOT, *m.name.split("/")); os.makedirs(os.path.dirname(path), exist_ok=True); src = t.extractfile(m)
            with open(path + ".part", "wb") as h:
                while b := src.read(1 << 20): h.write(b)
            os.utime(path + ".part", (m.mtime, m.mtime)); os.replace(path + ".part", path); want.discard(m.name)
    if p.wait() or want: sys.exit(f"Fetching failed, {len(want)} files missing. Try: kit.py remote fetch {name}")
    print(f"fetched in {time.time() - t0:.0f}s")


def unit(name): return f"gnmkit-{name}"


def follow(name):
    """Show the job's output until it ends. Returns its exit code."""
    char = f"characters/{name}"; at = 1; quiet = 0
    while True:
        # state is read before the log, so nothing printed at the end is missed
        p = ssh(f"cd {shlex.quote(config()['folder'])} && s=$(systemctl --user is-active {unit(name)}); tail -c +{at} {char}/remote.log; printf '{MARK.replace(chr(10), chr(92) + 'n')}%s %s' \"$s\" \"$(cat {char}/remote.rc 2>/dev/null)\"", stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        if p.returncode == 255 or MARK.encode() not in p.stdout:
            quiet += 1
            if quiet == 1: print("\n(connection lost; the job carries on, retrying)", flush=True)
            if quiet > 60: sys.exit("Can't reach the remote computer. Give the same command again later to pick the job up.")
            time.sleep(10); continue
        quiet = 0; text, end = p.stdout.rsplit(MARK.encode(), 1); at += len(text)
        print(text.decode("utf-8", "replace"), end="", flush=True); state, _, code = end.decode().partition(" ")
        if state not in ("active", "activating", "deactivating"):
            if code.strip(): return int(code)
            print(f"\nThe job was killed. Most likely it passed the {config().get('memory', '7G')} memory limit in .remote.json."); return 1
        time.sleep(4)


def active(name): return ssh(f"systemctl --user is-active -q {unit(name)}").returncode == 0


def run(name, args):
    c = config(); folder = c["folder"]; char = f"characters/{name}"
    if active(name): print("A job for this character is already running there; following it instead of starting another.")
    else:
        push(name); e = f"{folder}/.remote-env"
        job = f"mkdir -p {char}/work {char}/out; .venv/bin/python kit.py {shlex.join(args)} > {char}/remote.log 2>&1; echo $? > {char}/remote.rc"
        limits = [f"MemoryMax={c.get('memory', '7G')}", "MemorySwapMax=0", "OOMScoreAdjust=1000", "Nice=19", "CPUWeight=10", "IOSchedulingClass=idle", f"WorkingDirectory={folder}"]
        ask(f"cd {shlex.quote(folder)} && rm -f {char}/remote.rc && : > {char}/remote.log && systemd-run --user --collect -q --unit={unit(name)} "
            + " ".join("-p " + shlex.quote(x) for x in limits) + f" -E XDG_CACHE_HOME={shlex.quote(e + '/cache')} -E HF_HOME={shlex.quote(e + '/cache/huggingface')} -E KIT_DEVICE={shlex.quote(c.get('device', 'CPU'))} bash -c {shlex.quote(job)}")
    code = follow(name); fetch(name); return code


def main(action, name, everything=False):
    if action == "setup":
        ask(f"mkdir -p {shlex.quote(config()['folder'])}/characters"); push("example"); sh = open(os.path.join(ROOT, "tools", "remote_setup.sh"), "rb").read().replace(b"\r", b"")
        return ssh(f"cd {shlex.quote(config()['folder'])} && nice -n 19 bash -s", input=sh).returncode
    if action == "status":
        return ssh("systemctl --user list-units --no-legend 'gnmkit-*'; uptime; free -h | head -2").returncode
    if not name: sys.exit(f"Which character? kit.py remote {action} NAME")
    if action == "stop": return ssh(f"systemctl --user stop {unit(name)}").returncode
    fetch(name, everything)
