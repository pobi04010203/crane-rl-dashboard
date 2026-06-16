"""Shared bits between deploy_ssh.py and deploy_temp.py.

Both scripts: kill any prior pids, launch the local http server, then launch a
tunnel process and watch its stdout for a public URL announcement. The only real
differences are which tunnel command runs and how its URL is parsed, so those
pieces stay in the wrapper scripts and the boilerplate lives here.
"""
import os, signal, socket, subprocess, sys, time
from pathlib import Path

PUBLIC_URL_FILE = '/tmp/crane_public_url.txt'
HTTP_PID_FILE = '/tmp/crane_http.pid'
HTTP_LOG_FILE = '/tmp/crane_http.log'


def require_public_tunnel_opt_in():
    """Fail closed before exposing the dashboard through a public tunnel."""
    if os.environ.get('CRANE_ALLOW_PUBLIC_TUNNEL') != '1':
        print('Public tunnel disabled. Set CRANE_ALLOW_PUBLIC_TUNNEL=1 to opt in.')
        sys.exit(2)
    if not os.environ.get('CRANE_DASHBOARD_TOKEN'):
        print('Public tunnel requires CRANE_DASHBOARD_TOKEN for API protection.')
        sys.exit(2)


def kill_old_pids(pid_files):
    for pidfile in pid_files:
        try:
            pid = int(Path(pidfile).read_text().strip())
            os.kill(pid, signal.SIGTERM)
        except Exception:
            pass


def start_http_server(root: Path, port: int = 8765, ready_timeout: float = 5.0):
    """Launch app.py and wait until it actually accepts connections.

    Raises RuntimeError if the child exits early or the port never becomes reachable.
    The previous `time.sleep(1)` was just a guess: a missing module, port-in-use, or
    bad cwd would let the tunnel come up against a dead server with no signal.
    """
    log_fp = open(HTTP_LOG_FILE, 'w')
    env = os.environ.copy()
    env['PORT'] = str(port)
    proc = subprocess.Popen(
        ['python3', 'app.py'],
        cwd=root, stdout=log_fp, stderr=subprocess.STDOUT, start_new_session=True, env=env,
    )
    Path(HTTP_PID_FILE).write_text(str(proc.pid))
    deadline = time.monotonic() + ready_timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            log_fp.close()
            tail = ''
            try:
                tail = Path(HTTP_LOG_FILE).read_text(errors='replace')[-500:]
            except Exception:
                pass
            raise RuntimeError(f'http server exited early (rc={proc.returncode}); tail:\n{tail}')
        try:
            with socket.create_connection(('127.0.0.1', port), timeout=0.5):
                return proc
        except OSError:
            time.sleep(0.2)
    proc.terminate()
    log_fp.close()
    raise RuntimeError(f'http server did not accept connections on :{port} within {ready_timeout}s')


def wait_for_url(tunnel_proc, parse_line, timeout: float):
    """Read tunnel stdout line-by-line for up to `timeout` seconds.

    parse_line(line) returns a URL string when the line announces the public URL,
    or None to keep waiting. Returns (url, recent_lines_for_debug).
    """
    url = None
    buf = []
    start = time.time()
    while time.time() - start < timeout:
        line = tunnel_proc.stdout.readline()
        if line:
            buf.append(line)
            print(line, end='')
            url = parse_line(line)
            if url:
                Path(PUBLIC_URL_FILE).write_text(url)
                print('PUBLIC_URL=' + url)
                return url, buf
        elif tunnel_proc.poll() is not None:
            break
        else:
            time.sleep(0.1)
    return None, buf
