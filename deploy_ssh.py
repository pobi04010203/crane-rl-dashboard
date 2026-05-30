import re, subprocess, sys
from pathlib import Path
from _deploy_common import kill_old_pids, require_public_tunnel_opt_in, start_http_server, wait_for_url

ROOT = Path(__file__).resolve().parent
SSH_PID_FILE = '/tmp/crane_ssh.pid'

require_public_tunnel_opt_in()
kill_old_pids(['/tmp/crane_http.pid', SSH_PID_FILE])
server = start_http_server(ROOT)
ssh = subprocess.Popen(
    ['ssh', '-o', 'StrictHostKeyChecking=no', '-o', 'ServerAliveInterval=30',
     '-R', '80:localhost:8000', 'nokey@localhost.run'],
    cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True,
)
Path(SSH_PID_FILE).write_text(str(ssh.pid))


def parse(line):
    m = re.search(r'https://\S+(?:lhr\.life|localhost\.run)', line)
    if m and 'lhr.life' in m.group(0):
        return m.group(0).rstrip('.,]')
    return None


url, buf = wait_for_url(ssh, parse, timeout=25)
if not url:
    print('NO_URL')
    print(''.join(buf[-20:]))
    sys.exit(1)
print(f'PIDS server={server.pid} ssh={ssh.pid}')
