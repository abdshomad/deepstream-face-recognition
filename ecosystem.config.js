const fs = require("fs");
const path = require("path");

function parseEnv(envPath) {
  const env = {};
  if (!fs.existsSync(envPath)) return env;
  const lines = fs.readFileSync(envPath, "utf8").split(/\r?\n/);
  for (const raw of lines) {
    const line = raw.trim();
    if (!line || line.startsWith("#")) continue;
    const idx = line.indexOf("=");
    if (idx === -1) continue;
    const key = line.slice(0, idx).trim();
    const val = line.slice(idx + 1).trim().replace(/^["']|["']$/g, "");
    env[key] = val;
  }
  return env;
}

const envVars = parseEnv(path.join(__dirname, ".env"));
const port = envVars.PORT || "4060";
const host = envVars.HOST || "0.0.0.0";
const appName = envVars.APP_NAME || "deepstream-face-recognition";

module.exports = {
  apps: [
    {
      name: appName,
      cwd: __dirname,
      script: "/home/aiserver/miniconda3/bin/uvicorn",
      args: `web.app:app --host ${host} --port ${port}`,
      interpreter: "none",
      autorestart: true,
      watch: false,
      max_restarts: 20,
      restart_delay: 2000,
      env: {
        ...envVars,
        PYTHONUNBUFFERED: "1",
      },
    },
  ],
};
