const localtunnel = require('localtunnel');
(async () => {
  try {
    if (process.env.CRANE_ALLOW_PUBLIC_TUNNEL !== '1') {
      throw new Error('Public tunnel disabled. Set CRANE_ALLOW_PUBLIC_TUNNEL=1 to opt in.');
    }
    if (!process.env.CRANE_DASHBOARD_TOKEN) {
      throw new Error('Public tunnel requires CRANE_DASHBOARD_TOKEN for API protection.');
    }
    const tunnel = await localtunnel({ port: 8765 });
    console.log('PUBLIC_URL=' + tunnel.url);
    const heartbeat = setInterval(() => console.log('heartbeat ' + new Date().toISOString()), 30000);
    tunnel.on('close', () => {
      clearInterval(heartbeat);
      console.log('TUNNEL_CLOSED');
      process.exit(0);
    });
  } catch (err) {
    console.error(err);
    process.exit(1);
  }
})();
