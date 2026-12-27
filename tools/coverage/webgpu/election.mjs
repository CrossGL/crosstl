// Compare the WGSL subgroup election probe and its translation on the same Vulkan adapter.
// The reference calls subgroupElect directly. naga 30 cannot compile that call to SPIR-V.
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const { create, globals } = await import(pathToFileURL(join(process.argv[2], 'index.js')).href);
Object.assign(globalThis, globals);
const gpu = create(['backend=vulkan', 'enable-dawn-features=allow_unsafe_apis']);
const adapter = await gpu.requestAdapter();
if (!adapter?.features.has('subgroups')) {
  console.error('no Vulkan adapter with WebGPU subgroups');
  process.exit(2);
}
const device = await adapter.requestDevice({ requiredFeatures: ['subgroups'] });
const words = 64;
const guard = -12345;
const size = words * 4;

async function execute(code) {
  device.pushErrorScope('validation');
  const module = device.createShaderModule({ code });
  const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module } });
  // The unused input at slot 0 is absent in the automatic layout. The output must still be at slot 1.
  const output = device.createBuffer({
    size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
  });
  const readback = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const group = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [{ binding: 1, resource: { buffer: output } }],
  });
  device.queue.writeBuffer(output, 0, new Int32Array(words).fill(guard));
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, group);
  pass.dispatchWorkgroups(1);
  pass.end();
  encoder.copyBufferToBuffer(output, 0, readback, 0, size);
  device.queue.submit([encoder.finish()]);
  await readback.mapAsync(GPUMapMode.READ);
  const values = new Int32Array(readback.getMappedRange()).slice();
  readback.unmap();
  output.destroy();
  readback.destroy();
  const error = await device.popErrorScope();
  if (error) throw error;
  return values;
}

const [native, translated] = JSON.parse(readFileSync(0, 'utf8'));
const expected = await execute(native);
// The probe disables every third invocation, including lane 0 of the first subgroup.
if (!expected.includes(1) || expected.some((v, i) => i % 3 === 0 ? v !== guard : v !== 0 && v !== 1)) {
  console.error('invalid native subgroup election readback');
  process.exit(2);
}
const actual = await execute(translated).catch((error) => {
  if (error.reason !== 'validation' && !(error instanceof GPUValidationError)) throw error;
  console.error('invalid WebGPU translation: ' + error.message);
  process.exit(3);
});
device.destroy();
const lane = expected.findIndex((value, i) => actual[i] !== value);
if (lane !== -1) {
  console.error(`lane ${lane} expected ${expected[lane]}, got ${actual[lane]}`);
  process.exit(3);
}
process.exit(0);
