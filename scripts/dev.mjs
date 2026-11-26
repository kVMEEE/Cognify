import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = dirname(dirname(fileURLToPath(import.meta.url)));
const backend = join(root, 'backend');
const frontend = join(root, 'frontend');
const python = join(backend, '.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
const vite = join(frontend, 'node_modules/vite/bin/vite.js');
const children = [];
let stopping = false;

function stop(code = 0) {
  if (stopping) return;
  stopping = true;
  for (const child of children.reverse()) child.kill();
  process.exitCode = code;
}

function launch(command, args, cwd, name) {
  const child = spawn(command, args, { cwd, stdio: 'inherit', windowsHide: true, env: { ...process.env, PYTHONUNBUFFERED: '1' } });
  children.push(child);
  child.on('error', error => { console.error(`${name}: ${error.message}`); stop(1); });
  child.on('exit', code => { if (!stopping) { console.error(`${name} stopped (${code ?? 'terminated'}).`); stop(code || 1); } });
}

async function backendReady() {
  try {
    const response = await fetch('http://127.0.0.1:8000/openapi.json', { signal: AbortSignal.timeout(1500) });
    return response.ok && (await response.json()).info?.title === 'Cognify AI';
  } catch { return false; }
}

async function frontendReady() {
  try {
    const response = await fetch('http://127.0.0.1:5173/', { signal: AbortSignal.timeout(1500) });
    return response.ok && (await response.text()).includes('<title>Cognify AI');
  } catch { return false; }
}

async function waitFor(check, name) {
  const deadline = Date.now() + 60_000;
  while (!stopping && Date.now() < deadline) {
    if (await check()) return;
    await new Promise(resolve => setTimeout(resolve, 400));
  }
  throw new Error(`${name} did not become ready. Check the startup logs above.`);
}

for (const signal of ['SIGINT', 'SIGTERM']) process.on(signal, () => stop());
process.on('exit', () => stop());

try {
  if (!existsSync(python)) throw new Error('Install backend dependencies first: run uv sync --python 3.12 --extra dev in backend.');
  if (!existsSync(vite)) throw new Error('Install frontend dependencies first: run npm ci in frontend.');
  if (!await backendReady()) {
    console.log('Starting Cognify backend…');
    launch(python, ['-m', 'uvicorn', 'app.main:app', '--host', '127.0.0.1', '--port', '8000'], backend, 'Backend');
    await waitFor(backendReady, 'Backend');
  } else console.log('Using the running Cognify backend.');
  if (!await frontendReady()) {
    console.log('Starting Cognify frontend…');
    launch(process.execPath, [vite, '--host', '127.0.0.1', '--port', '5173', '--strictPort'], frontend, 'Frontend');
    await waitFor(frontendReady, 'Frontend');
  } else console.log('Using the running Cognify frontend.');
  console.log('\nCognify is ready: http://localhost:5173\nAPI documentation: http://127.0.0.1:8000/docs');
} catch (error) {
  console.error(error.message);
  stop(1);
}
