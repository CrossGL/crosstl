// Draw 8 by 8 pixels with a WGSL fragment shader that compares with a mipmapped depth texture, on Dawn.
// usage: node wgsl_depth_levels.mjs PACKAGE < {"code", "view", "location", "bindings", "draws"}
// Every texel of the texture holds (256 * (5 * layer + level) + x + width * y) / 8192. Prints one image per uniform
// value in "draws", or {"skipped": reason} without a Vulkan device.
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const job = JSON.parse(readFileSync(0, 'utf8'));
const { create, globals } = await import(pathToFileURL(join(process.argv[2], 'index.js')).href);
Object.assign(globalThis, globals);
const gpu = create(['backend=vulkan', 'enable-dawn-features=allow_unsafe_apis']);
const adapter = await gpu.requestAdapter();
if (!adapter) {
  console.log(JSON.stringify({skipped: 'no Vulkan adapter'}));
  process.exit(0);
}
const device = await adapter.requestDevice();
device.onuncapturederror = event => {
  console.error(event.error.message.slice(0, 1500));
  process.exit(1);
};

const vertexCode = `
struct Varyings { @builtin(position) position: vec4<f32>, @location(${job.location}) at: vec4<f32> };
@vertex fn vertex(@builtin(vertex_index) i: u32) -> Varyings {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return Varyings(vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0), vec4<f32>(uv, 0.0, 1.0));
}`;
const depthCode = `
override part: f32;
override width: f32;
@fragment fn fragment(@builtin(position) p: vec4<f32>) -> @builtin(frag_depth) f32 {
    return (part * 256.0 + floor(p.x) + width * floor(p.y)) / 8192.0;
}`;
const vertex = {module: device.createShaderModule({code: vertexCode})};
const depths = device.createShaderModule({code: depthCode});
const layers = job.view === '2d' ? 1 : 6;
const texture = device.createTexture({
  size: [16, 16, layers], mipLevelCount: 5, format: 'depth32float',
  usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
});
const uploads = device.createCommandEncoder();
for (let layer = 0; layer < layers; ++layer) {
  for (let level = 0; level < 5; ++level) {
    const pipeline = device.createRenderPipeline({
      layout: 'auto', vertex,
      fragment: {module: depths, targets: [], constants: {part: 5 * layer + level, width: 16 >> level}},
      depthStencil: {format: 'depth32float', depthWriteEnabled: true, depthCompare: 'always'},
    });
    const view = texture.createView({
      dimension: '2d', baseMipLevel: level, mipLevelCount: 1, baseArrayLayer: layer, arrayLayerCount: 1,
    });
    const pass = uploads.beginRenderPass({
      colorAttachments: [],
      depthStencilAttachment: {view, depthLoadOp: 'clear', depthStoreOp: 'store', depthClearValue: 0},
    });
    pass.setPipeline(pipeline);
    pass.draw(3);
    pass.end();
  }
}
device.queue.submit([uploads.finish()]);

const format = 'rgba32float';
const pipeline = await device.createRenderPipelineAsync({
  layout: 'auto', vertex, fragment: {module: device.createShaderModule({code: job.code}), targets: [{format}]},
});
const uniform = device.createBuffer({size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST});
const group = device.createBindGroup({
  layout: pipeline.getBindGroupLayout(0), entries: [
    {binding: job.bindings.texture, resource: texture.createView({dimension: job.view})},
    {binding: job.bindings.sampler, resource: device.createSampler({
      compare: 'less-equal', addressModeU: 'repeat', addressModeV: 'repeat',
    })},
    {binding: job.bindings.uniform, resource: {buffer: uniform}},
  ],
});
const target = device.createTexture({
  size: [8, 8], format, usage: GPUTextureUsage.COPY_SRC | GPUTextureUsage.RENDER_ATTACHMENT,
});
const images = [];
for (const values of job.draws) {
  device.queue.writeBuffer(uniform, 0, new Float32Array(values));
  const output = device.createBuffer({size: 8 * 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginRenderPass({colorAttachments: [
    {view: target.createView(), clearValue: [-1, -1, -1, -1], loadOp: 'clear', storeOp: 'store'},
  ]});
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, group);
  pass.draw(3);
  pass.end();
  encoder.copyTextureToBuffer({texture: target}, {buffer: output, bytesPerRow: 256}, [8, 8]);
  device.queue.submit([encoder.finish()]);
  await output.mapAsync(GPUMapMode.READ);
  const all = new Float32Array(output.getMappedRange());
  const image = [];
  for (let y = 0; y < 8; ++y) image.push(...all.subarray(64 * y, 64 * y + 32));
  images.push(image);
}
console.log(JSON.stringify(images));
process.exit(0);
