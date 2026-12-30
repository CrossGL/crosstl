// Compare the native WGSL and its translation on the same Dawn device.
// Return raw f32 words. The expected image is computed independently in Python.
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const [native, translated, output, depth] = JSON.parse(readFileSync(0, 'utf8'));
const { create, globals } = await import(pathToFileURL(join(process.argv[2], 'index.js')).href);
Object.assign(globalThis, globals);
const gpu = create(['backend=vulkan', 'enable-dawn-features=allow_unsafe_apis']);
const adapter = await gpu.requestAdapter();
if (!adapter) {
  console.error('no Vulkan adapter');
  process.exit(2);
}
const device = await adapter.requestDevice();
let lost = false;
device.lost.then(() => { lost = true; });
device.onuncapturederror = () => { lost = true; };

// The vertex shader's UV spans a 4 by 4 viewport with clear guard pixels on all sides.
// Sub-texel offsets avoid sampling the edges of texels in all three mip levels.
const vertexCode = `
struct Varyings {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};
@vertex fn vertex(@builtin(vertex_index) i: u32) -> Varyings {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return Varyings(vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0),
                    uv + vec2<f32>(0.03125, 0.0625));
}`;

// Render depths above, below and equal to the reference into a depth-only attachment.
const depthCode = `
override phase: i32;
@fragment fn fragment(@builtin(position) p: vec4<f32>) -> @builtin(frag_depth) f32 {
    let x = floor(p.x);
    let y = floor(p.y);
    let d = (i32(2.0 * x + y) + phase) % 3;
    return x * 0.25 + 0.15625 + (f32(d) - 1.0) * 0.0625;
}
`;

async function upload(draw) {
  if (depth) {
    const tex = device.createTexture({
      size: [4, 4], format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    const pipeline = await device.createRenderPipelineAsync({
      layout: 'auto',
      vertex: {module: device.createShaderModule({code: vertexCode})},
      fragment: {module: device.createShaderModule({code: depthCode}), targets: [], constants: {phase: draw}},
      depthStencil: {format: 'depth32float', depthWriteEnabled: true, depthCompare: 'always'},
    });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [],
      depthStencilAttachment: {
        view: tex.createView(), depthLoadOp: 'clear', depthStoreOp: 'store', depthClearValue: 0,
      },
    });
    pass.setPipeline(pipeline);
    pass.draw(3);
    pass.end();
    device.queue.submit([encoder.finish()]);
    return tex;
  }
  const tex = device.createTexture({
    size: [16, 16], mipLevelCount: 5, format: 'rgba16float',
    usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING,
  });
  for (let i = 0; i < 5; ++i) {
    const n = 16 >> i;
    const bits = new Uint16Array(4 * n * n);
    // Exact binary16 values encode the level in the exponent and the channel in the significand.
    for (let j = 0; j < bits.length; ++j) bits[j] = (draw << 15) | ((14 + i) << 10) | j;
    device.queue.writeTexture({texture: tex, mipLevel: i}, bits, {bytesPerRow: n * 8}, [n, n]);
  }
  return tex;
}

async function drawSamples(source, binding) {
  device.pushErrorScope('validation');
  const format = 'rgba32float';
  const pipeline = await device.createRenderPipelineAsync({
    layout: 'auto',
    vertex: {module: device.createShaderModule({code: vertexCode})},
    fragment: {module: device.createShaderModule({code: source}), targets: [{format}]},
  });
  const result = [];
  for (let draw = 0; draw < 2; ++draw) {
    const tex = await upload(draw);
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0), entries: [
        {binding, resource: tex.createView()},
        {binding: binding + 1, resource: device.createSampler(depth ? {compare: 'less-equal'} : {})},
      ],
    });
    const target = device.createTexture({
      size: [6, 6], format, usage: GPUTextureUsage.COPY_SRC | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    const output = device.createBuffer({size: 6 * 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginRenderPass({colorAttachments: [
      {view: target.createView(), clearValue: [-13, -7, -11, -9], loadOp: 'clear', storeOp: 'store'},
    ]});
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.setViewport(1, 1, 4, 4, 0, 1);
    pass.setScissorRect(1, 1, 4, 4);
    pass.draw(3);
    pass.end();
    encoder.copyTextureToBuffer({texture: target}, {buffer: output, bytesPerRow: 256}, [6, 6]);
    device.queue.submit([encoder.finish()]);
    await output.mapAsync(GPUMapMode.READ);
    const bits = new Uint32Array(output.getMappedRange());
    for (let y = 0; y < 6; ++y) result.push(...bits.subarray(y * 64, y * 64 + 24));
    output.unmap();
    output.destroy();
    target.destroy();
    tex.destroy();
  }
  const error = await device.popErrorScope();
  if (lost) throw new Error('WebGPU device lost');
  if (error) throw error;
  return result;
}

function invalid(error) {
  return !lost && (error.reason === 'validation' || error instanceof GPUValidationError);
}
function firstLine(error) {
  return error.message.trim().split('\n', 1)[0].slice(0, 300);
}

// A round trip must retain bindings 8 and 9. The standalone CrossGL source
// declares its first combined sampler, whose two bindings start at zero.
const reference = await drawSamples(native, 8).catch(error => {
  if (!invalid(error)) throw error;
  console.error('invalid WebGPU reference: ' + firstLine(error));
  process.exit(2);
});
const actual = await drawSamples(translated, output ? 0 : 8).catch(error => {
  if (!invalid(error)) throw error;
  return {rejected: firstLine(error)};
});
device.destroy();
process.stdout.write(JSON.stringify([reference, actual]), () => process.exit(0));
