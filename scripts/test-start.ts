import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';

async function loadChromium() {
  try {
    const pw = await import('playwright');
    return pw.chromium;
  } catch {
    console.error('Playwright is required to run test:start.');
    console.error('Install it with: npm install -D playwright && npx playwright install chromium');
    process.exit(1);
  }
}

const DIST_DIR = path.resolve(import.meta.dirname, '../dist');
const OUT_PNG = path.resolve(import.meta.dirname, '../renders/estuary-drive.png');

const MIME: Record<string, string> = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.glb': 'model/gltf-binary',
  '.png': 'image/png',
  '.json': 'application/json',
};

function startStaticServer(): Promise<{ server: http.Server; url: string }> {
  return new Promise((resolve) => {
    const server = http.createServer((req, res) => {
      const reqPath = (req.url || '/').split('?')[0];
      const rel = reqPath === '/' ? 'index.html' : reqPath.replace(/^\/+/, '');
      const full = path.join(DIST_DIR, rel);
      if (!fs.existsSync(full) || fs.statSync(full).isDirectory()) {
        res.writeHead(404);
        res.end('Not found');
        return;
      }
      const ext = path.extname(full);
      res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream' });
      fs.createReadStream(full).pipe(res);
    });
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      const port = typeof addr === 'object' && addr ? addr.port : 4178;
      resolve({ server, url: `http://127.0.0.1:${port}/` });
    });
  });
}

async function main() {
  const chromium = await loadChromium();
  const { server, url } = await startStaticServer();
  const errors: string[] = [];

  const browser = await chromium.launch({
    headless: true,
    args: [
      '--enable-unsafe-webgpu',
      '--enable-features=Vulkan',
      '--use-angle=gl',
      '--ignore-gpu-blocklist',
      '--enable-gpu',
    ],
  });

  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 720 } });
    page.on('pageerror', (err: Error) => {
      console.error('PAGEERROR:', err.message);
      errors.push(`PAGEERROR: ${err.message}`);
    });
    page.on('console', (msg: { type(): string; text(): string }) => {
      if (msg.type() === 'error' || msg.type() === 'warning') {
        console.error(`CONSOLE[${msg.type()}]:`, msg.text());
      }
      if (msg.type() === 'error' || (msg.type() === 'warning' && msg.text().includes('Invalid'))) {
        errors.push(`CONSOLE_${msg.type().toUpperCase()}: ${msg.text()}`);
      }
    });

    await page.goto(url, { waitUntil: 'networkidle', timeout: 20000 });
    await page.waitForFunction(
      () => Boolean((window as unknown as { __estuary?: { ready: boolean; frames: number } }).__estuary?.ready) &&
        ((window as unknown as { __estuary?: { frames: number } }).__estuary?.frames ?? 0) >= 15,
      { timeout: 15000 },
    );

    const before = await page.evaluate(
      () => (window as unknown as { __estuary: { frames: number; fps: number; roverPos: number[]; tideY: number } }).__estuary,
    );

    fs.mkdirSync(path.dirname(OUT_PNG), { recursive: true });
    const startPng = path.resolve(import.meta.dirname, '../renders/estuary-start.png');
    await page.screenshot({ path: startPng });

    // Also verify golden hour (18.2h) and moonlit night (20.5h) from the time-of-day slider
    await page.evaluate(() => {
      (window as unknown as { __estuary?: { setSunHour: (h: number) => void } }).__estuary?.setSunHour(18.2);
    });
    await page.waitForTimeout(300);
    const goldenPng = path.resolve(import.meta.dirname, '../renders/estuary-golden.png');
    await page.screenshot({ path: goldenPng });

    await page.evaluate(() => {
      (window as unknown as { __estuary?: { setSunHour: (h: number) => void } }).__estuary?.setSunHour(20.5);
    });
    await page.waitForTimeout(300);
    const nightPng = path.resolve(import.meta.dirname, '../renders/estuary-night.png');
    await page.screenshot({ path: nightPng });

    await page.evaluate(() => {
      (window as unknown as { __estuary?: { setSunHour: (h: number) => void } }).__estuary?.setSunHour(7.5);
    });
    await page.waitForTimeout(300);

    // Drive forward for 1.8 seconds through the shallow turquoise creek toward the sandbar spit
    await page.keyboard.down('KeyW');
    await page.waitForTimeout(1800);
    await page.keyboard.up('KeyW');
    await page.waitForTimeout(350);

    const after = await page.evaluate(
      () => (window as unknown as { __estuary: { frames: number; fps: number; roverPos: number[]; tideY: number } }).__estuary,
    );

    await page.screenshot({ path: OUT_PNG });

    // Capture a low wheel-level close-up to inspect mud ruts, water caustics, and dune grass
    await page.evaluate(() => {
      (window as unknown as { __estuary?: { setCameraMode: (m: string) => void } }).__estuary?.setCameraMode('wheel');
    });
    await page.waitForTimeout(700);
    const closePng = path.resolve(import.meta.dirname, '../renders/estuary-closeup.png');
    await page.screenshot({ path: closePng });

    console.log('Before:', JSON.stringify(before));
    console.log('After: ', JSON.stringify(after));
    console.log('Screenshots:', OUT_PNG, closePng);

    if (errors.length > 0) {
      console.error('Errors detected:\n' + errors.join('\n'));
      process.exitCode = 1;
    }
  } finally {
    await browser.close();
    server.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
