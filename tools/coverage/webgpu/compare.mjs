// Compare a native WGSL probe and its translation on the same Vulkan adapter.
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const [native, translated, input, sizes] = JSON.parse(readFileSync(0, 'utf8'));
const election = input === null;
const lanes = 64;
const guard = 0xa5a5a5a5;
// One extra word exposes a translation that writes past the last invocation.
const size = (lanes + 1) * Uint32Array.BYTES_PER_ELEMENT;
if (!election && (input.length !== lanes ||
    input.some((v) => !Number.isInteger(v) || v < 0 || v > 0xffffffff))) {
  throw new Error('expected 64 unsigned input words');
}

const { create, globals } = await import(pathToFileURL(join(process.argv[2], 'index.js')).href);
Object.assign(globalThis, globals);
const gpu = create(['backend=vulkan', 'enable-dawn-features=allow_unsafe_apis']);
const adapter = await gpu.requestAdapter();
if (!adapter || (election && !adapter.features.has('subgroups'))) {
  console.error('no Vulkan adapter' + (election ? ' with WebGPU subgroups' : ''));
  process.exit(2);
}
const device = await adapter.requestDevice({ requiredFeatures: election ? ['subgroups'] : [] });

async function execute(code, constants = {}) {
  device.pushErrorScope('validation');
  const module = device.createShaderModule({ code });
  const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, constants } });
  const output = device.createBuffer({
    size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
  });
  const readback = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const entries = [{ binding: 1, resource: { buffer: output } }];
  // Election's unused input is absent in the automatic layout. For workgroup arrays, start each
  // dispatch with fresh input so a write by the reference cannot alter what the translation reads.
  let source;
  if (!election) {
    const data = new Uint32Array(input);
    source = device.createBuffer({
      size: data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(source, 0, data);
    entries.push({ binding: 0, resource: { buffer: source } });
  }
  const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
  device.queue.writeBuffer(output, 0, new Uint32Array(lanes + 1).fill(guard));
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, group);
  pass.dispatchWorkgroups(election ? 1 : lanes);
  pass.end();
  encoder.copyBufferToBuffer(output, 0, readback, 0, size);
  device.queue.submit([encoder.finish()]);
  await readback.mapAsync(GPUMapMode.READ);
  const values = new Uint32Array(readback.getMappedRange()).slice();
  readback.unmap();
  source?.destroy();
  output.destroy();
  readback.destroy();
  const error = await device.popErrorScope();
  if (error) throw error;
  return values;
}

const expected = await execute(native);
const invalid = expected.findIndex((value, i) => {
  if (i === lanes || (election && i % 3 === 0)) return value !== guard;
  return election ? value !== 0 && value !== 1 : value === guard;
});
if (invalid !== -1 || (election && !expected.includes(1))) {
  console.error('invalid native readback' + (invalid === -1 ? '' : ' at lane ' + invalid));
  process.exit(2);
}
const actual = await execute(translated, sizes).catch((error) => {
  if (error.reason !== 'validation' && !(error instanceof GPUValidationError)) throw error;
  console.error('invalid WebGPU translation: ' + error.message.trim().split('\n', 1)[0]);
  process.exit(3);
});
device.destroy();
const lane = expected.findIndex((value, i) => actual[i] !== value);
if (lane !== -1) {
  console.error(`lane ${lane} expected ${expected[lane]}, got ${actual[lane]}`);
  process.exit(3);
}
process.exit(0);
