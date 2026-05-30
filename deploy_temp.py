import subprocess, sys
from pathlib import Path
from _deploy_common import kill_old_pids, require_public_tunnel_opt_in, start_http_server, wait_for_url

ROOT = Path(__file__).resolve().parent
LT_PID_FILE = '/tmp/crane_lt.pid'

require_public_tunnel_opt_in()
kill_old_pids(['/tmp/crane_http.pid', LT_PID_FILE])
server = start_http_server(ROOT)
lt = subprocess.Popen(
    ['npx', '--yes', 'localtunnel', '--port', '8000'],
    cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    text=True, bufsize=1, start_new_session=True,
)
Path(LT_PID_FILE).write_text(str(lt.pid))


def parse(line):
    if 'your url is:' in line:
        return line.split('your url is:', 1)[1].strip()
    return None


url, _ = wait_for_url(lt, parse, timeout=20)
if not url:
    print('NO_URL')
    sys.exit(1)
print(f'PIDS server={server.pid} tunnel={lt.pid}')
