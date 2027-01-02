// Only the browser process is shared. Every request runs the production draw in a new context.
import { createInterface } from 'node:readline';
import { openBrowser, readPage } from '../../tools/coverage/webgpu/webgl.mjs';

const browser = await openBrowser(process.argv[2], process.argv[3]);
try {
  let serial = 0;
  const lines = createInterface({ input: process.stdin, crlfDelay: Infinity });
  for await (const line of lines) {
    const result = await readPage(browser, JSON.parse(line));
    if (browser.contexts().length) throw new Error('WebGL page retained a browser context');
    console.log(JSON.stringify([++serial, result]));
  }
} finally {
  await browser.close();
}
