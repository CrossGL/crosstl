// Draw the unmodified probes on a real WebGL 2 context. The page has no network access.
// Shader text is data passed to shaderSource, never part of the page's JavaScript.
import { readFileSync, realpathSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

export async function openBrowser(playwright, chrome) {
  const { chromium } = await import(pathToFileURL(join(playwright, 'index.mjs')).href);
  return chromium.launch({
    executablePath: chrome || undefined, headless: true, chromiumSandbox: true,
    args: ['--use-gl=angle', '--use-angle=swiftshader', '--host-resolver-rules=MAP * ~NOTFOUND'],
  });
}

export async function readPage(browser, inputs) {
  // newPage creates a private context, disposed along with this page.
  const page = await browser.newPage();
  try {
    await page.route('**/*', route => route.abort());
    const result = await page.evaluate(draw, inputs);
    return { ...result, browser: browser.version() };
  } finally {
    await page.close();
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(realpathSync(process.argv[1])).href) {
  const inputs = JSON.parse(readFileSync(0, 'utf8'));
  const browser = await openBrowser(process.argv[2], process.argv[3]);
  try {
    console.log(JSON.stringify(await readPage(browser, inputs)));
  } finally {
    await browser.close();
  }
}

function draw({ requests, positions }) {
  const gl = document.createElement('canvas').getContext('webgl2', { antialias: false });
  if (!gl) throw new Error('WebGL 2 is unavailable');
  const debug = gl.getExtension('WEBGL_debug_renderer_info');
  const renderer = debug && gl.getParameter(debug.UNMASKED_RENDERER_WEBGL);
  const version = gl.getParameter(gl.VERSION);
  if (!version.startsWith('WebGL 2.0') || !renderer || !renderer.includes('SwiftShader')) {
    throw new Error('Expected WebGL 2 on SwiftShader, found ' + version + ' on ' + renderer);
  }

  function check() {
    const error = gl.getError();
    if (gl.isContextLost() || error !== gl.NO_ERROR) throw new Error('WebGL context or API error ' + error);
  }

  // Exact, unclamped RGBA32F pixels. Keep the second attachment for the MRT probe.
  function framebuffer() {
    if (!gl.getExtension('EXT_color_buffer_float')) return false;
    gl.bindFramebuffer(gl.FRAMEBUFFER, gl.createFramebuffer());
    for (const attachment of [gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]) {
      const texture = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32F, 16, 4);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, attachment, gl.TEXTURE_2D, texture, 0);
    }
    const depth = gl.createRenderbuffer();
    gl.bindRenderbuffer(gl.RENDERBUFFER, depth);
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT32F, 16, 4);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depth);
    gl.viewport(0, 0, 4, 4);
    check();
    return gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
  }

  const renderable = framebuffer();
  function companion(name, fromGles, quad = false) {
    const point = name === 'point-coordinate';
    const centroid = name === 'centroid-interpolation';
    const qualifier = name === 'flat-interpolation' ? 'flat ' : centroid ? 'centroid ' : '';
    const views = name === 'view-index' ? '#extension GL_OVR_multiview2 : require\nlayout(num_views=2) in;' : '';
    // The oversized triangle's last vertex supplies the flat input. For the
    // centroid test shrink the edge from x+y=8 to x+y=3.625 pixels instead.
    // ESSL 300 names the location-zero input. Bind that interface on the
    // vertex companion, leaving the translated fragment untouched.
    const varying = fromGles ? 'cgl_location_0' : 'uv';
    if (quad) {
      // Same 12 corners and z as the Vulkan draw. Rotate each triangle so
      // flat inputs have the same provoking vertex despite the API convention.
      return `#version 300 es
        ${qualifier}out vec2 ${varying};
        const ivec2 corners[12] = ivec2[12](
           ivec2(0,0), ivec2(1,0), ivec2(0,1), ivec2(0,1), ivec2(1,0), ivec2(1,1),
           ivec2(1,0), ivec2(1,1), ivec2(2,0), ivec2(2,0), ivec2(1,1), ivec2(2,1));
        void main() {
          int i = (gl_VertexID / 3) * 3 + (gl_VertexID + 1) % 3;
          ${varying} = vec2(corners[i]) * vec2(0.5, 1.0);
          gl_Position = vec4(${varying} * 2.0 - 1.0, -0.25, 1.0);
        }`;
    }
    return `#version 300 es
      ${views}
      ${qualifier}out vec2 ${varying};
      void main() {
        ${varying} = ${point ? 'vec2(0.75, 0.25)' : 'vec2((gl_VertexID << 1) & 2, gl_VertexID & 2)'};
        ${centroid ? `${varying} *= 0.453125;` : ""}
        gl_Position = ${point ? 'vec4(0.0, 0.0, 0.0, 1.0)' : `vec4(${varying} * 2.0 - 1.0, 0.0, 1.0)`};
        gl_PointSize = 4.0;
      }`;
  }

  function multiviewPixels(multiview, fromGles) {
    const previous = gl.getParameter(gl.FRAMEBUFFER_BINDING);
    const output = gl.createFramebuffer(), layer = gl.createFramebuffer();
    const texture = gl.createTexture();
    try {
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, texture);
      gl.texStorage3D(gl.TEXTURE_2D_ARRAY, 1, gl.RGBA32F, 4, 4, 2);
      gl.bindFramebuffer(gl.FRAMEBUFFER, output);
      multiview.framebufferTextureMultiviewOVR(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, texture, 0, 0, 2);
      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
        return { unrun: 'no two-view floating-point framebuffer' };
      }
      if (fromGles) {
        const attachment = key => gl.getFramebufferAttachmentParameter(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, key);
        if (attachment(multiview.FRAMEBUFFER_ATTACHMENT_TEXTURE_NUM_VIEWS_OVR) !== 2 ||
            attachment(multiview.FRAMEBUFFER_ATTACHMENT_TEXTURE_BASE_VIEW_INDEX_OVR) !== 0) {
          return { unrun: 'unexpected WebGL multiview attachment' };
        }
      }
      gl.clearBufferfv(gl.COLOR, 0, [-1, -2, -3, -4]);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      // A multiview attachment cannot be read directly. Reattach each
      // layer to a normal framebuffer after the single two-view draw.
      gl.bindFramebuffer(gl.FRAMEBUFFER, layer);
      const values = [];
      for (let view = 0; view < 2; ++view) {
        gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, texture, 0, view);
        if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
          return { unrun: 'no multiview layer readback' };
        }
        const pixels = new Float32Array(64);
        gl.readPixels(0, 0, 4, 4, gl.RGBA, gl.FLOAT, pixels);
        values.push(...pixels);
      }
      return fromGles ? { values, multiview: true } : { values };
    } finally {
      gl.bindFramebuffer(gl.FRAMEBUFFER, previous);
      gl.deleteTexture(texture);
      gl.deleteFramebuffer(layer);
      gl.deleteFramebuffer(output);
    }
  }

  function centroidPixels(fromGles) {
    const previous = gl.getParameter(gl.FRAMEBUFFER_BINDING);
    const draw = gl.createFramebuffer(), color = gl.createRenderbuffer();
    try {
      gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
      if (fromGles) gl.clearBufferfv(gl.COLOR, 0, [-1, -2, -3, -4]);
      gl.bindFramebuffer(gl.FRAMEBUFFER, draw);
      gl.bindRenderbuffer(gl.RENDERBUFFER, color);
      gl.renderbufferStorageMultisample(gl.RENDERBUFFER, 4, gl.RGBA32F, 4, 4);
      if (fromGles && gl.getRenderbufferParameter(gl.RENDERBUFFER, gl.RENDERBUFFER_SAMPLES) !== 4) {
        return { unrun: 'unexpected WebGL sample count' };
      }
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.RENDERBUFFER, color);
      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
        return { unrun: 'no four-sample floating-point framebuffer' };
      }
      gl.clearBufferfv(gl.COLOR, 0, [0, 0, 0, 0]);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, previous);
      gl.blitFramebuffer(0, 0, 4, 4, 0, 0, 4, 4, gl.COLOR_BUFFER_BIT, gl.NEAREST);
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, previous);
      gl.readBuffer(gl.COLOR_ATTACHMENT0);
      const pixels = new Float32Array(64);
      gl.readPixels(0, 0, 4, 4, gl.RGBA, gl.FLOAT, pixels);
      const values = Array.from(pixels);
      return fromGles ? { values, centroid: true } : { values };
    } finally {
      gl.bindFramebuffer(gl.FRAMEBUFFER, previous);
      gl.deleteRenderbuffer(color);
      gl.deleteFramebuffer(draw);
    }
  }

  function pixels(name, words = false, quad = false) {
    const attachments = [gl.COLOR_ATTACHMENT0];
    if (name === 'multiple-render-targets') attachments.push(gl.COLOR_ATTACHMENT1);
    gl.drawBuffers(attachments);
    const depth = name === 'fragment-depth';
    const discard = name === 'discard';
    const draws = quad ? 1 : depth ? 4 : (discard || name === 'front-facing') ? 2 : 1;
    const values = [];
    for (let pass = 0; pass < draws; ++pass) {
      gl.frontFace(name === 'front-facing' && pass === 1 ? gl.CW : gl.CCW);
      // A fixed store of the first clear color cannot preserve both backgrounds.
      const clear = quad ? [-11, -12, -13, -14] : discard && pass === 1 ? [-5, -6, -7, -8] : [-1, -2, -3, -4];
      attachments.forEach((_, i) => gl.clearBufferfv(gl.COLOR, i, clear));
      if (depth) {
        // Only one column should match the exact depth stored for this pass.
        gl.enable(gl.DEPTH_TEST);
        gl.depthFunc(gl.EQUAL);
        gl.clearBufferfv(gl.DEPTH, 0, [0.25 + (pass + 0.5) / 8]);
      }
      if (name === 'point-coordinate') gl.drawArrays(gl.POINTS, 0, 1);
      else gl.drawArrays(gl.TRIANGLES, 0, quad ? 12 : 3);
      for (const attachment of attachments) {
        gl.readBuffer(attachment);
        const data = new Float32Array(64);
        gl.readPixels(0, 0, 4, 4, gl.RGBA, gl.FLOAT, data);
        values.push(...(words ? new Uint32Array(data.buffer) : data));
      }
    }
    gl.disable(gl.DEPTH_TEST);
    return values;
  }

  function vertexLayout(program, size) {
    // ANGLE may include the integer IDs in ACTIVE_ATTRIBUTES. Neither is an input binding.
    const count = gl.getProgramParameter(program, gl.ACTIVE_ATTRIBUTES);
    let position = false;
    for (let i = 0; i < count; ++i) {
      const field = gl.getActiveAttrib(program, i);
      if (!field || field.size !== 1) return false;
      if (field.type === gl.INT && ['gl_VertexID', 'gl_InstanceID'].includes(field.name)) continue;
      if (position || field.name !== 'position' || field.type !== gl.FLOAT_VEC4) return false;
      position = true;
    }
    if (!position || gl.getAttribLocation(program, 'position') !== 0 ||
        gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS) !== 0 ||
        gl.getProgramParameter(program, gl.ACTIVE_UNIFORM_BLOCKS) !== 0 ||
        gl.getProgramParameter(program, gl.TRANSFORM_FEEDBACK_BUFFER_MODE) !== gl.INTERLEAVED_ATTRIBS) return false;
    const expected = [['gl_Position', gl.FLOAT_VEC4]];
    if (size) expected.push(['gl_PointSize', gl.FLOAT]);
    return gl.getProgramParameter(program, gl.TRANSFORM_FEEDBACK_VARYINGS) === expected.length &&
      expected.every(([name, type], index) => {
        const field = gl.getTransformFeedbackVarying(program, index);
        return field && field.name === name && field.type === type && field.size === 1;
      });
  }

  function feedback(size) {
    const input = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, input);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(positions.flat()), gl.STATIC_DRAW);
    gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 0, 0);
    gl.enableVertexAttribArray(0);
    const data = new Float32Array((size ? 5 : 4) * positions.length * 2 + 4).fill(-99);
    const output = gl.createBuffer();
    gl.bindBufferBase(gl.TRANSFORM_FEEDBACK_BUFFER, 0, output);
    gl.bufferData(gl.TRANSFORM_FEEDBACK_BUFFER, data, gl.DYNAMIC_READ);
    gl.enable(gl.RASTERIZER_DISCARD);
    gl.beginTransformFeedback(gl.POINTS);
    gl.drawArraysInstanced(gl.POINTS, 0, positions.length, 2);
    gl.endTransformFeedback();
    gl.disable(gl.RASTERIZER_DISCARD);
    gl.getBufferSubData(gl.TRANSFORM_FEEDBACK_BUFFER, 0, data);
    gl.disableVertexAttribArray(0);
    gl.deleteBuffer(input);
    gl.deleteBuffer(output);
    return Array.from(data);
  }

  function bindTextures(program, { sampler, kind, count, width, height, levels }, textures, fromGles) {
    const types = {
      '2D': [gl.TEXTURE_2D, gl.SAMPLER_2D, 1],
      '3D': [gl.TEXTURE_3D, gl.SAMPLER_3D, 3],
      'CUBE': [gl.TEXTURE_CUBE_MAP, gl.SAMPLER_CUBE, 6],
      '2D_ARRAY': [gl.TEXTURE_2D_ARRAY, gl.SAMPLER_2D_ARRAY, 3],
    };
    const [target, type, depth] = types[kind];
    const name = j => count === 1 ? sampler : sampler + '[' + j + ']';
    const active = gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS);
    const info = Array.from({ length: active }, (_, j) => gl.getActiveUniform(program, j))
      .find(item => item.name === name(0));
    if (!info || info.type !== type || info.size !== count) return false;

    // A distinct exact RGBA32F pattern for each face, layer, mip and unit.
    function texels(unit, level, first, layers, w, h) {
      const data = new Float32Array(w * h * layers * 4);
      let i = 0;
      for (let z = first; z < first + layers; ++z) {
        for (let y = 0; y < h; ++y) {
          for (let x = 0; x < w; ++x) {
            const v = 1 + x + 8*y + 40*z + 64*(level + unit);
            data.set([v / 256, (2*v - 480) / 256, 1 + v / 256, 1 - v / 256], i);
            i += 4;
          }
        }
      }
      return data;
    }

    for (let unit = 0; unit < count; ++unit) {
      const location = gl.getUniformLocation(program, name(unit));
      if (!location) return false;
      // Move off default unit zero so the shader cannot accidentally sample
      // a framebuffer attachment. Check both locations of a sampler array.
      const binding = unit + (fromGles ? 8 : 1);
      if (fromGles && gl.getUniform(program, location) !== 0) return false;
      gl.uniform1i(location, binding);
      if (gl.getUniform(program, location) !== binding) return false;
      gl.activeTexture(gl.TEXTURE0 + binding);
      const texture = gl.createTexture();
      textures.push(texture);
      gl.bindTexture(target, texture);
      gl.texParameteri(target, gl.TEXTURE_MIN_FILTER, gl.NEAREST_MIPMAP_NEAREST);
      gl.texParameteri(target, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(target, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(target, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      if (target === gl.TEXTURE_3D || target === gl.TEXTURE_2D_ARRAY) {
        gl.texStorage3D(target, levels, gl.RGBA32F, width, height, depth);
        gl.texSubImage3D(target, 0, 0, 0, 0, width, height, depth, gl.RGBA, gl.FLOAT,
          texels(unit, 0, 0, depth, width, height));
      } else {
        gl.texStorage2D(target, levels, gl.RGBA32F, width, height);
        for (let level = 0; level < levels; ++level) {
          const w = Math.max(1, width >> level), h = Math.max(1, height >> level);
          for (let face = 0; face < depth; ++face) {
            const image = target === gl.TEXTURE_2D ? target : gl.TEXTURE_CUBE_MAP_POSITIVE_X + face;
            gl.texSubImage2D(image, level, 0, 0, w, h, gl.RGBA, gl.FLOAT, texels(unit, level, face, 1, w, h));
          }
        }
      }
    }
    return true;
  }

  function paramsIndex(program, active, params, translated) {
    const block = gl.getUniformBlockIndex(program, 'Params');
    if (block === gl.INVALID_INDEX ||
        gl.getActiveUniformBlockParameter(program, block, gl.UNIFORM_BLOCK_BINDING) !== 0 ||
        gl.getActiveUniformBlockParameter(program, block, gl.UNIFORM_BLOCK_DATA_SIZE) !== params.size * 4) {
      return -1;
    }
    const fields = translated && params.registers
      ? [['crossgl_cbuffer_registers[0]', 'UNSIGNED_INT_VEC4', 0, params.size / 4, 4]]
      : params.fields;
    const members = gl.getActiveUniformBlockParameter(program, block, gl.UNIFORM_BLOCK_ACTIVE_UNIFORM_INDICES);
    if (members.length !== fields.length) return -1;
    const indices = fields.map(([name]) => active.findIndex(item => item.name === name));
    if (indices.some(index => !members.includes(index))) return -1;
    const offsets = gl.getActiveUniforms(program, indices, gl.UNIFORM_OFFSET);
    const arrays = gl.getActiveUniforms(program, indices, gl.UNIFORM_ARRAY_STRIDE);
    const matrices = gl.getActiveUniforms(program, indices, gl.UNIFORM_MATRIX_STRIDE);
    const rows = gl.getActiveUniforms(program, indices, gl.UNIFORM_IS_ROW_MAJOR);
    for (const [i, [, type, offset, size = 1, stride = 0, matrix = 0, row = false]] of fields.entries()) {
      const info = active[indices[i]];
      if (info.type !== gl[type] || info.size !== size || offsets[i] !== offset * 4 ||
          arrays[i] !== stride * 4 || matrices[i] !== matrix * 4 || Boolean(rows[i]) !== row) return -1;
    }
    return block;
  }

  function uniformRows(program, names, block, { samples, wordInputs, wordOutputs, params, texture, fromGles }, translated) {
    // Native and direct shaders use loose arrays. The round trip groups them
    // into one std140 block in source order, with a 16-byte stride per element.
    const count = gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS);
    const blocks = gl.getProgramParameter(program, gl.ACTIVE_UNIFORM_BLOCKS);
    const mismatch = { rebound: 'unexpected WebGL uniform layout' };
    const fieldCount = params ? (translated && params.registers ? 1 : params.fields.length) : 0;
    if (count !== names.length + fieldCount + Number(Boolean(texture)) || blocks !== Number(block) + Number(Boolean(params))) return mismatch;
    const active = Array.from({ length: count }, (_, i) => gl.getActiveUniform(program, i));
    const indices = names.map(key => active.findIndex(item => item.name === key + '[0]'));
    const types = { fin: gl.FLOAT, iin: gl.INT, uin: gl.UNSIGNED_INT };
    const arrays = names.map(key => ({ fin: Float32Array, iin: Int32Array, uin: Uint32Array })[key]);
    for (const [j, index] of indices.entries()) {
      const info = active[index];
      if (!info || info.size !== 32 || info.type !== types[names[j]]) {
        return mismatch;
      }
    }
    const index = params ? paramsIndex(program, active, params, translated) : -1;
    if (params && index < 0) return { rebound: 'unexpected WebGL Params block' };
    const storage = new ArrayBuffer(512 * names.length);
    const locations = [];
    let buffer;
    if (block) {
      const offsets = gl.getActiveUniforms(program, indices, gl.UNIFORM_OFFSET);
      const strides = gl.getActiveUniforms(program, indices, gl.UNIFORM_ARRAY_STRIDE);
      const input = gl.getUniformBlockIndex(program, fromGles ? 'B0' : 'Uniforms');
      if (input === gl.INVALID_INDEX || input === index ||
          gl.getActiveUniforms(program, indices, gl.UNIFORM_BLOCK_INDEX).some(slot => slot !== input) ||
          gl.getActiveUniformBlockParameter(program, input, gl.UNIFORM_BLOCK_BINDING) !== 0 ||
          gl.getActiveUniformBlockParameter(program, input, gl.UNIFORM_BLOCK_DATA_SIZE) !== storage.byteLength ||
          offsets.some((offset, i) => offset !== 512 * i) || strides.some(stride => stride !== 16)) {
        return mismatch;
      }
      buffer = gl.createBuffer();
      gl.bindBufferBase(gl.UNIFORM_BUFFER, 0, buffer);
    } else {
      for (const name of names) {
        const location = gl.getUniformLocation(program, name + '[0]');
        if (!location) return mismatch;
        locations.push(location);
      }
    }

    // Program-local block indices are independent of binding points. Keep
    // the round-trip input arrays at 0 and bind the verified Params at 1.
    const constants = params ? gl.createBuffer() : null;
    if (params) {
      gl.uniformBlockBinding(program, index, 1);
      gl.bindBufferBase(gl.UNIFORM_BUFFER, 1, constants);
    }

    // Draw each input pair into a separate pixel and read the entire row once.
    // Other array elements differ from index 0 even after a wrong reindexing.
    gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
    gl.readBuffer(gl.COLOR_ATTACHMENT0);
    gl.clearBufferfv(gl.COLOR, 0, [-1, -2, -3, -4]);
    for (let k = 0; k < 16; ++k) {
      for (const [i, ArrayType] of arrays.entries()) {
        const data = block ? new ArrayType(storage, 512 * i, 128) : new ArrayType(32);
        // Keep the original bits of signed zeros, infinities and NaNs across JSON.
        const elements = wordInputs ? new Uint32Array(data.buffer, data.byteOffset, data.length) : data;
        const row = samples && samples[names[i]][k];
        for (let j = 0; j < 32; ++j) {
          const sample = j === 0 ? k : (k + 1 + j % 15) % 16;
          const value = names[i] === 'iin' ? sample : (5 * sample % 16) * 0.5 - 3.75;
          // Keep sentinels beyond the arguments to detect an incorrect index.
          elements[j * (block ? 4 : 1)] = row ? (row[j] ?? 8 + sample) : value;
        }
        if (!block) {
          if (names[i] === 'iin') gl.uniform1iv(locations[i], data);
          else if (names[i] === 'uin') gl.uniform1uiv(locations[i], data);
          else gl.uniform1fv(locations[i], data);
        }
      }
      if (block) {
        gl.bindBuffer(gl.UNIFORM_BUFFER, buffer);
        gl.bufferData(gl.UNIFORM_BUFFER, storage, gl.DYNAMIC_DRAW);
      }
      if (params) {
        gl.bindBuffer(gl.UNIFORM_BUFFER, constants);
        gl.bufferData(gl.UNIFORM_BUFFER, new Uint32Array(params.rows[k]), gl.DYNAMIC_DRAW);
      }
      gl.viewport(k, 0, 1, 1);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
    gl.viewport(0, 0, 4, 4);
    if (block) gl.deleteBuffer(buffer);
    if (params) {
      const actual = new Uint32Array(params.size);
      gl.getBufferSubData(gl.UNIFORM_BUFFER, 0, actual);
      gl.deleteBuffer(constants);
      if (actual.some((v, j) => v !== params.rows[15][j])) return mismatch;
    }
    const values = new Float32Array(64);
    gl.readPixels(0, 0, 16, 1, gl.RGBA, gl.FLOAT, values);
    return { values: Array.from(wordOutputs ? new Uint32Array(values.buffer) : values) };
  }

  function fragmentControl(name, location = true) {
    const varying = location ? 'cgl_location_0' : 'uv';
    const centroid = name === 'centroid-interpolation';
    const qualifier = name === 'flat-interpolation' ? 'flat ' : centroid ? 'centroid ' : '';
    const view = name === 'view-index';
    return `#version 300 es
      ${view ? '#extension GL_OVR_multiview2 : require' : ''}
      precision highp float;
      ${qualifier}in vec2 ${varying};
      out vec4 color;
      void main() { color = vec4(${varying}, ${view ? 'float(gl_ViewID_OVR)' : '0.0'}, 1.0); }`;
  }

  function read(request, source, index) {
    const { name, vertex, inputs, roundTrip, texture } = request;
    // ESSL 300 imports location zero by name for GLSL. HLSL, Slang and
    // WGSL preserve the original fragment input name instead.
    const location = request.fromGles || request.vulkanSource === 'glsl';
    const textures = [];
    if (!vertex && !renderable) return { unrun: 'no floating-point framebuffer' };
    const multiview = name === 'view-index' ? gl.getExtension('OVR_multiview2') : null;
    if (name === 'view-index' && (!multiview || gl.getParameter(multiview.MAX_VIEWS_OVR) < 2)) {
      return { unrun: 'no two-view OVR_multiview2 support' };
    }
    if (name === 'centroid-interpolation' &&
        !gl.getInternalformatParameter(gl.RENDERBUFFER, gl.RGBA32F, gl.SAMPLES).includes(4)) {
      return { unrun: 'no four-sample RGBA32F support' };
    }
    const invariant = name === 'invariant-position';
    const debug = invariant ? gl.getExtension('WEBGL_debug_shaders') : null;
    if (invariant && !debug) return { unrun: 'no compiled position metadata' };
    let module;
    const program = gl.createProgram();
    const size = name === 'point-size';
    try {
      const fragment = '#version 300 es\nprecision highp float; out vec4 color; void main(){color=vec4(0.0);}';
      for (const [type, code] of [
        [gl.VERTEX_SHADER, vertex ? source : companion(name, location, request.quad)],
        [gl.FRAGMENT_SHADER, vertex ? fragment : source],
      ]) {
        const shader = gl.createShader(type);
        gl.shaderSource(shader, code);
        gl.compileShader(shader);
        if (invariant && type === gl.VERTEX_SHADER && gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
          module = debug.getTranslatedShaderSource(shader);
        }
        gl.attachShader(program, shader);
        gl.deleteShader(shader);
        if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
          const log = gl.getShaderInfoLog(shader) || 'compilation failed';
          if (code !== source) return { unrun: 'companion shader failed: ' + log };
          return { rejected: log };
        }
      }
      if (vertex) {
        gl.bindAttribLocation(program, 0, 'position');
        gl.transformFeedbackVaryings(program,
          size ? ['gl_Position', 'gl_PointSize'] : ['gl_Position'], gl.INTERLEAVED_ATTRIBS);
      }
      gl.linkProgram(program);
      if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
        const log = gl.getProgramInfoLog(program) || 'link failed';
        if (request.fromGles || request.vulkanSource) {
          // Confirm the same companion links with the expected interface.
          const stage = vertex ? gl.VERTEX_SHADER : gl.FRAGMENT_SHADER;
          const original = gl.getAttachedShaders(program).find(
            shader => gl.getShaderParameter(shader, gl.SHADER_TYPE) === stage);
          gl.detachShader(program, original);
          const control = gl.createShader(stage);
          gl.shaderSource(control, vertex ?
            '#version 300 es\nin vec4 position; void main(){ gl_Position=position; gl_PointSize=2.0; }' :
            fragmentControl(name, location));
          gl.compileShader(control);
          gl.attachShader(program, control);
          gl.deleteShader(control);
          gl.linkProgram(program);
          if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
            return { unrun: 'WebGL companion failed the location-zero control' };
          }
        }
        return { rejected: log };
      }
      if (vertex && request.fromGles && !vertexLayout(program, size)) {
        return { rebound: 'expected position at location 0 and the original vertex feedback layout' };
      }
      gl.useProgram(program);
      // An unused sampler may disappear only on the untouched constant-color
      // draw. Its separately validated result projection must actively read it.
      const inactive = request.fromGles && request.constantColor && texture &&
        gl.getUniformLocation(program, texture.sampler) === null;
      if (texture && !inactive && !bindTextures(program, texture, textures, request.fromGles)) {
        return { rebound: 'unexpected WebGL sampler type, length or unit' };
      }
      if (request.vulkanSource) return { words: pixels(name, true, request.quad) };
      if (invariant) return { values: feedback(false), module };
      if (multiview) return multiviewPixels(multiview, request.fromGles);
      if (name === 'centroid-interpolation') return centroidPixels(request.fromGles);
      if (inputs.length && request.fromGles) {
        if (gl.getFragDataLocation(program, 'fragColor') !== 0) {
          return { rebound: 'expected WebGL color at location 0' };
        }
        return uniformRows(program, inputs, true, inactive ? { ...request, texture: null } : request, true);
      }
      if (inputs.length) return uniformRows(program, inputs, roundTrip && index === 1, request, index === 1);
      return { values: vertex ? feedback(size) : pixels(name) };
    } finally {
      for (const bound of textures) gl.deleteTexture(bound);
      if (textures.length) gl.activeTexture(gl.TEXTURE0);
      gl.deleteProgram(program);
      check();
    }
  }

  // The same reference is shared by both directions and mutation controls.
  // Cache only successful reads in this context, with the complete draw state.
  // roundTrip affects only the translation, which always executes separately.
  const native = new Map();
  const results = requests.map(row => row.sources.map((source, i) => {
    if (row.fromGles && ['centroid-interpolation', 'view-index'].includes(row.name)) {
      // A working resolve or array attachment must also reproduce the
      // expected pixels under a separately compiled, known-good shader.
      const measured = read(row, source, i);
      if (!measured.values) return measured;
      const control = read(row, fragmentControl(row.name), i);
      return { ...measured, control: control.values };
    }
    if (row.vulkanQuad) {
      // Keep the browser's own controls, then match the native geometry
      // in a fresh program using the very same translated fragment.
      const ordinary = read(row, source, i);
      if (!ordinary.words) return ordinary;
      const aligned = read({ ...row, quad: true }, source, i);
      if (!aligned.words) return { unrun: 'WebGL 2 draw on the Vulkan geometry failed' };
      return { ...ordinary, quad: aligned.words };
    }
    if (i || row.fromGles || row.vulkanSource) return read(row, source, i);
    // JSON normally folds -0 to 0. Mark negative zeros in the numeric
    // payloads so the key preserves the sign of every uniform value.
    const key = JSON.stringify({ ...row, sources: [source], roundTrip: false },
      (_, value) => Object.is(value, -0) ? '-0' : value);
    if (native.has(key)) return native.get(key);
    const result = read(row, source, i);
    if (result.values) native.set(key, result);
    return result;
  }));
  return { version, renderer, results };
}
