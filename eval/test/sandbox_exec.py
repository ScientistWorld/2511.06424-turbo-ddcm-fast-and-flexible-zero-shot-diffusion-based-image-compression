"""Run one codec phase in a sealed namespace (launched by the evaluator via
``unshare --user --map-root-user --mount --ipc --fork``).

usage: python3 -I sandbox_exec.py PHASE_DIR WORKSPACE CODEC MODE MAX_BYTES

Inside the namespace, before the codec starts:
  * PHASE_DIR (in/ out/ log/ scratch/ hook/) is mounted at /tmp, so the
    codec sees only its own phase files there, never the evaluator's files or
    another phase's;
  * /dev/shm and /var/tmp are fresh, empty tmpfs mounts;
  * <WORKSPACE>/eval/test (hidden test assets) and the evaluator's run
    directory (the parent of PHASE_DIR: other phases, logs) are covered by
    empty tmpfs mounts;
  * every other writable mount (workspace, container root, ...) is remounted
    read-only, so nothing the codec writes outside /tmp/out, /tmp/log and
    /tmp/scratch survives the phase;
  * /tmp/hook (the compute-accounting hook) is read-only;
  * the codec then runs in a nested user namespace without any privilege over
    these mounts, so it cannot undo them.
The launcher is a child subreaper: when the codec exits, every process it
left behind (daemons included, they are reparented to the launcher) is
killed. The phase has its own IPC namespace, so its SysV IPC objects die with
it. (No PID namespace: two sandboxes starting CUDA at the same moment with
identical namespace PIDs made CUDA initialization fail, error 304.)
"""

import ctypes
import json
import os
import signal
import subprocess
import sys
import time

MS_RDONLY, MS_NOSUID, MS_NODEV, MS_NOEXEC = 1, 2, 4, 8
MS_REMOUNT, MS_NOATIME, MS_NODIRATIME, MS_BIND = 32, 1024, 2048, 4096
MS_RELATIME, MS_STRICTATIME = 1 << 21, 1 << 24
OPT_FLAGS = {"nosuid": MS_NOSUID, "nodev": MS_NODEV, "noexec": MS_NOEXEC, "noatime": MS_NOATIME,
             "nodiratime": MS_NODIRATIME, "relatime": MS_RELATIME, "strictatime": MS_STRICTATIME}

PR_SET_CHILD_SUBREAPER = 36
_libc = ctypes.CDLL(None, use_errno=True)
_libc.mount.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_ulong, ctypes.c_char_p]


def mount(src, target, fstype, flags, data=None):
    enc = lambda s: s.encode() if s is not None else None
    if _libc.mount(enc(src), enc(target), enc(fstype), flags, enc(data)) != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"mount {target}: {os.strerror(err)}")


def mount_table():
    rows = []
    with open("/proc/self/mountinfo") as fh:
        for line in fh:
            f = line.split()
            sep = f.index("-")
            point = f[4].encode().decode("unicode_escape")
            rows.append((point, f[5].split(","), f[sep + 1]))
    return rows


def make_readonly(point, opts):
    flags = MS_REMOUNT | MS_BIND | MS_RDONLY
    for o in opts:
        flags |= OPT_FLAGS.get(o, 0)
    mount(None, point, None, flags)


def seal(phase, workspace):
    report = {"sealed": [], "unsealed": [], "errors": []}
    skip = set(filter(None, os.environ.get("GYM_SANDBOX_DEBUG_SKIP", "").split(",")))  # diagnostics only
    mount(phase, "/tmp", None, MS_BIND)
    # Hide the evaluator's run directory (other phases, logs) behind an empty tmpfs.
    run_dir = os.path.dirname(os.path.abspath(phase))
    hidden_run = None
    if run_dir not in ("/", "/tmp"):
        mount("tmpfs", run_dir, "tmpfs", MS_NOSUID | MS_NODEV, "size=64k,mode=755")
        hidden_run = run_dir
    for d in ("/dev/shm", "/var/tmp"):
        if d == "/dev/shm" and "shm" in skip:
            continue
        if os.path.isdir(d) and not os.path.islink(d):
            try:
                mount("tmpfs", d, "tmpfs", MS_NOSUID | MS_NODEV, "mode=1777")
            except OSError as exc:
                report["errors"].append(str(exc))
    hidden = os.path.join(workspace, "eval", "test")
    if os.path.isdir(hidden):
        mount("tmpfs", hidden, "tmpfs", MS_NOSUID | MS_NODEV, "size=64k,mode=755")
    mount("/tmp/hook", "/tmp/hook", None, MS_BIND)
    make_readonly("/tmp/hook", ["nosuid", "nodev"])
    keep = {"/tmp", "/dev/shm", "/var/tmp", hidden, hidden_run}
    for point, opts, fstype in mount_table():
        if "rw" not in opts or point in keep or point.startswith("/tmp/"):
            continue
        if point.startswith(("/proc", "/sys", "/dev")):
            continue  # pseudo filesystems / device nodes
        try:
            make_readonly(point, opts)
            report["sealed"].append(point)
        except OSError as exc:
            report["unsealed"].append(f"{point} ({fstype}): {exc.strerror}")
    return report


def check(workspace):
    """Self-test used by the evaluator's probe."""
    problems = []
    try:
        fd = os.open(os.path.join(workspace, ".gym_sandbox_probe"), os.O_CREAT | os.O_WRONLY, 0o600)
        os.close(fd)
        os.unlink(os.path.join(workspace, ".gym_sandbox_probe"))
        problems.append("workspace is writable")
    except OSError:
        pass
    hidden = os.path.join(workspace, "eval", "test")
    if os.path.isdir(hidden) and os.listdir(hidden):
        problems.append("eval/test is visible")
    try:
        open("/tmp/hook/x", "w").close()
        problems.append("/tmp/hook is writable")
    except OSError:
        pass
    return problems


def kill_leftovers(max_rounds=100):
    """Kill every process reparented to this subreaper; return how many."""
    me, killed = os.getpid(), 0
    for _ in range(max_rounds):
        kids = []
        for d in os.listdir("/proc"):
            if not d.isdigit():
                continue
            try:
                with open(f"/proc/{d}/stat") as fh:
                    stat = fh.read()
                ppid = int(stat[stat.rindex(")") + 2:].split()[1])
            except (OSError, ValueError, IndexError):
                continue
            if ppid == me:
                kids.append(int(d))
        if not kids:
            break
        for k in kids:
            try:
                os.kill(k, signal.SIGKILL)
                killed += 1
            except OSError:
                pass
        deadline = time.time() + 5
        while time.time() < deadline:
            try:
                pid, _ = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                break
            if pid == 0:
                time.sleep(0.01)
    return killed


def drop_mount_privileges():
    os.unshare(os.CLONE_NEWUSER)
    with open("/proc/self/setgroups", "w") as fh:
        fh.write("deny")
    with open("/proc/self/uid_map", "w") as fh:
        fh.write("0 0 1\n")
    with open("/proc/self/gid_map", "w") as fh:
        fh.write("0 0 1\n")


def main():
    phase, workspace, codec, mode, max_bytes = sys.argv[1:6]
    try:
        report = seal(phase, workspace)
    except OSError as exc:
        print(f"[sandbox] setup failed: {exc}", flush=True)
        return 125
    os.chdir(workspace)
    if "userns2" not in os.environ.get("GYM_SANDBOX_DEBUG_SKIP", "").split(","):
        drop_mount_privileges()
    if mode == "probe":
        report["problems"] = check(workspace)
        sys.stdout.write("[sandbox] " + json.dumps(report) + "\n")
        sys.stdout.flush()
        return 0 if not report["problems"] else 126
    sys.stdout.write(f"[sandbox] sealed={len(report['sealed'])} unsealed={report['unsealed']} errors={report['errors']}\n")
    sys.stdout.flush()
    _libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0)
    proc = subprocess.run(["bash", codec, mode, "/tmp/in", "/tmp/out", max_bytes])
    n = kill_leftovers()
    if n:
        sys.stdout.write(f"[sandbox] killed {n} leftover process(es)\n")
        sys.stdout.flush()
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
