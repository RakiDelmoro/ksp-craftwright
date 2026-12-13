"use strict";
/* Draws the designed craft with the game's own part models, in the Design section of the page.
 *
 * The program serves the craft as /api/craft (every part's place, the ids of its models, and the
 * model and texture files it cannot read itself), each model as /api/craft/model (geometry in the
 * part's own space) and each texture as /api/craft/texture. This file turns those into WebGL 2
 * draw calls: drag turns the craft, the wheel zooms, a double-click resets the view.
 *
 * When the program cannot open the player's KSP folder (it runs elsewhere, say), the page reads
 * the files it asks for from a folder the player chooses and hands them over, one by one, to
 * /api/craft/file. Nothing is written to the folder.
 */
(() => {
  const canvas = document.getElementById("preview");
  const status = document.getElementById("previewStatus");
  if (!canvas || !status) return;

  const say = (text, kind) => { status.textContent = text; status.dataset.kind = kind || ""; };
  let gl = null;
  try { gl = canvas.getContext("webgl2", { antialias: true }); } catch (err) { gl = null; }
  if (!gl) {
    say("This browser cannot draw 3D (WebGL 2 is not available). The craft file itself is not affected.", "error");
    return;
  }
  const s3tc = gl.getExtension("WEBGL_compressed_texture_s3tc");

  // ---- shaders -------------------------------------------------------------------------

  const VERT = `#version 300 es
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNrm;
layout(location = 2) in vec2 aUv;
uniform mat4 uViewProj;
uniform mat4 uModel;
uniform mat3 uNormal;
uniform vec4 uUv;
out vec3 vN;
out vec2 vUv;
void main() {
  gl_Position = uViewProj * (uModel * vec4(aPos, 1.0));
  vN = uNormal * aNrm;
  vUv = aUv * uUv.xy + uUv.zw;
}`;
  const FRAG = `#version 300 es
precision mediump float;
in vec3 vN;
in vec2 vUv;
uniform sampler2D uTex;
uniform int uHasTex;
uniform int uCutout;
uniform int uBlend;
uniform vec4 uColor;
uniform vec3 uLight;
uniform vec3 uEye;
out vec4 outColor;
void main() {
  vec4 c = (uHasTex == 1 ? texture(uTex, vUv) : vec4(0.72, 0.72, 0.74, 1.0)) * uColor;
  if (uCutout == 1 && c.a < 0.5) discard;
  vec3 n = dot(vN, vN) < 1e-12 ? vec3(0.0, 1.0, 0.0) : normalize(vN);
  // Two-sided lighting: the game's frame is left-handed, so triangles face the other way here.
  float key = abs(dot(n, uLight));
  float fill = abs(dot(n, uEye));
  // The game adds its ambient light to the key light, so a surface facing the light is brighter
  // than its texture; a dark part still reads as dark, a white one keeps its shading.
  outColor = vec4(c.rgb * (0.55 + 0.7 * key + 0.25 * fill), uBlend == 1 ? c.a : 1.0);
}`;

  function compile(type, source) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader) || "a shader did not compile");
    return shader;
  }
  const program = gl.createProgram();
  try {
    gl.attachShader(program, compile(gl.VERTEX_SHADER, VERT));
    gl.attachShader(program, compile(gl.FRAGMENT_SHADER, FRAG));
    gl.linkProgram(program);
  } catch (err) {
    say(`This browser could not build the 3D shaders (${err.message}).`, "error");
    return;
  }
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    say(`This browser could not build the 3D shaders (${gl.getProgramInfoLog(program)}).`, "error");
    return;
  }
  const U = {};
  for (const name of ["uViewProj", "uModel", "uNormal", "uUv", "uTex", "uHasTex", "uCutout", "uBlend", "uColor", "uLight", "uEye"]) {
    U[name] = gl.getUniformLocation(program, name);
  }

  // ---- matrices (column-major, like WebGL) -----------------------------------------------

  function mul(a, b) {
    const out = new Float32Array(16);
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
      let sum = 0;
      for (let k = 0; k < 4; k++) sum += a[k * 4 + r] * b[c * 4 + k];
      out[c * 4 + r] = sum;
    }
    return out;
  }
  function perspective(fov, aspect, near, far) {
    const f = 1 / Math.tan(fov / 2);
    const out = new Float32Array(16);
    out[0] = f / aspect;
    out[5] = f;
    out[10] = (far + near) / (near - far);
    out[11] = -1;
    out[14] = 2 * far * near / (near - far);
    return out;
  }
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const unit = (a) => { const n = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / n, a[1] / n, a[2] / n]; };
  function lookAt(eye, at) {  // the up axis is +Y
    const z = unit([eye[0] - at[0], eye[1] - at[1], eye[2] - at[2]]);
    const x = unit(cross([0, 1, 0], z));
    const y = cross(z, x);
    return new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, eye), -dot(y, eye), -dot(z, eye), 1]);
  }
  function place(pos, rot) {  // translation * rotation, the rotation a quaternion x y z w
    const [x, y, z, w] = rot;
    return new Float32Array([
      1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w), 0,
      2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w), 0,
      2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y), 0,
      pos[0], pos[1], pos[2], 1]);
  }
  function normalMatrix(m) {  // the cofactors of the upper 3x3: the inverse transpose, up to a factor the shader does not need
    const a00 = m[0], a10 = m[1], a20 = m[2], a01 = m[4], a11 = m[5], a21 = m[6], a02 = m[8], a12 = m[9], a22 = m[10];
    // Column-major, as WebGL reads it: column 0 is the cofactors of row 0.
    return new Float32Array([
      a11 * a22 - a12 * a21, a02 * a21 - a01 * a22, a01 * a12 - a02 * a11,
      a12 * a20 - a10 * a22, a00 * a22 - a02 * a20, a02 * a10 - a00 * a12,
      a10 * a21 - a11 * a20, a01 * a20 - a00 * a21, a00 * a11 - a01 * a10]);
  }
  // The game's frame is left-handed; WebGL's is right-handed. Mirroring Z once shows the craft
  // as it is rather than its mirror image.
  const MIRROR_Z = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1]);

  // ---- the scene ------------------------------------------------------------------------

  const FOV = 35 * Math.PI / 180;
  let scene = null;  // { draws, center, radius }
  const camera = { yaw: 0.6, pitch: 0.25, distance: 10 };
  let pending = false;

  function request() {
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => { pending = false; draw(); });
  }

  function draw() {
    if (!scene) return;
    const scale = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(1, Math.round(canvas.clientWidth * scale));
    const height = Math.max(1, Math.round(canvas.clientHeight * scale));
    if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
    gl.viewport(0, 0, width, height);
    gl.depthMask(true);
    gl.clearColor(0.40, 0.43, 0.47, 1);  // a mid grey: dark and white parts both stand out from it
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.BLEND);
    gl.useProgram(program);

    const { center, radius } = scene;
    const distance = camera.distance;
    const cp = Math.cos(camera.pitch);
    const eye = [center[0] + distance * cp * Math.sin(camera.yaw), center[1] + distance * Math.sin(camera.pitch), center[2] + distance * cp * Math.cos(camera.yaw)];
    const near = Math.max(0.05, (distance - radius) * 0.5);
    const far = distance + radius * 2 + 10;
    const viewProj = mul(perspective(FOV, width / height, near, far), mul(lookAt(eye, center), MIRROR_Z));
    gl.uniformMatrix4fv(U.uViewProj, false, viewProj);
    // The key light rides with the camera, above and beside it, so the side being looked at is lit.
    const toEye = unit([eye[0] - center[0], eye[1] - center[1], eye[2] - center[2]]);
    const side = unit(cross([0, 1, 0], toEye));
    const above = cross(toEye, side);
    gl.uniform3fv(U.uLight, unit([toEye[0] + 0.55 * above[0] + 0.45 * side[0], toEye[1] + 0.55 * above[1] + 0.45 * side[1], toEye[2] + 0.55 * above[2] + 0.45 * side[2]]));
    gl.uniform3fv(U.uEye, toEye);
    gl.uniform1i(U.uTex, 0);
    gl.activeTexture(gl.TEXTURE0);

    for (const blended of [false, true]) {
      if (blended) {  // see-through surfaces last, without writing depth
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.depthMask(false);
      }
      for (const d of scene.draws) {
        if (d.material.blend !== blended) continue;
        gl.uniformMatrix4fv(U.uModel, false, d.matrix);
        gl.uniformMatrix3fv(U.uNormal, false, normalMatrix(d.matrix));
        gl.uniform4f(U.uUv, d.material.uvScale[0], d.material.uvScale[1], d.material.uvOffset[0], d.material.uvOffset[1]);
        gl.uniform4fv(U.uColor, d.material.color);
        gl.uniform1i(U.uHasTex, d.texture ? 1 : 0);
        gl.uniform1i(U.uCutout, d.material.cutout ? 1 : 0);
        gl.uniform1i(U.uBlend, blended ? 1 : 0);
        gl.bindTexture(gl.TEXTURE_2D, d.texture);
        gl.bindVertexArray(d.vao);
        gl.drawElements(gl.TRIANGLES, d.count, gl.UNSIGNED_INT, 0);
      }
    }
    gl.bindVertexArray(null);
    gl.depthMask(true);
    gl.disable(gl.BLEND);
  }

  function fit() {
    if (!scene) return;
    camera.distance = scene.radius / Math.sin(FOV / 2) * 1.05;
    camera.yaw = 0.6;
    camera.pitch = 0.25;
  }

  let drag = null;
  canvas.addEventListener("pointerdown", (event) => {
    drag = { x: event.clientX, y: event.clientY, yaw: camera.yaw, pitch: camera.pitch };
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener("pointermove", (event) => {
    if (!drag) return;
    camera.yaw = drag.yaw - (event.clientX - drag.x) * 0.008;
    camera.pitch = Math.max(-1.5, Math.min(1.5, drag.pitch + (event.clientY - drag.y) * 0.008));
    request();
  });
  const release = () => { drag = null; };
  canvas.addEventListener("pointerup", release);
  canvas.addEventListener("pointercancel", release);
  canvas.addEventListener("wheel", (event) => {
    event.preventDefault();
    if (!scene) return;
    camera.distance = Math.max(scene.radius * 0.2, Math.min(scene.radius * 20, camera.distance * Math.exp(event.deltaY * 0.001)));
    request();
  }, { passive: false });
  canvas.addEventListener("dblclick", () => { fit(); request(); });
  new ResizeObserver(request).observe(canvas);

  // ---- models ---------------------------------------------------------------------------

  async function fetchBytes(url) {
    const res = await fetch(url);
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).error || `${url} failed: ${res.statusText}`);
    return { data: await res.arrayBuffer(), type: res.headers.get("content-type") || "" };
  }

  function uploadModel(buffer) {
    const head = new DataView(buffer);
    if (head.getUint32(0, true) !== 0x314d5743) throw new Error("the model is not in the program's format");
    const length = head.getUint32(4, true);
    const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, length)));
    const base = 8 + length;
    const meshes = header.meshes.map((m) => {
      const floats = (offset, count) => new Float32Array(buffer, base + offset, count);
      const attribute = (offset, count) => {
        const vbo = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
        gl.bufferData(gl.ARRAY_BUFFER, floats(offset, count), gl.STATIC_DRAW);
        return vbo;
      };
      const groups = m.groups.map(([offset, count]) => {
        const ibo = gl.createBuffer();
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(buffer, base + offset, count), gl.STATIC_DRAW);
        return { ibo, count };
      });
      return { position: attribute(m.positions, m.count * 3), normal: attribute(m.normals, m.count * 3), uv: attribute(m.uvs, m.count * 2), groups };
    });
    return { header, meshes };
  }

  function makeVao(mesh, group) {
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    for (const [index, buffer, size] of [[0, mesh.position, 3], [1, mesh.normal, 3], [2, mesh.uv, 2]]) {
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
      gl.enableVertexAttribArray(index);
      gl.vertexAttribPointer(index, size, gl.FLOAT, false, 0, 0);
    }
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, group.ibo);
    gl.bindVertexArray(null);
    return vao;
  }

  // ---- textures -------------------------------------------------------------------------

  const FOURCC = { 0x31545844: "DXT1", 0x33545844: "DXT3", 0x35545844: "DXT5" };

  function parseDds(data) {
    const view = new DataView(data);
    if (view.getUint32(0, true) !== 0x20534444) return null;  // "DDS "
    const width = view.getUint32(16, true), height = view.getUint32(12, true);
    const mips = Math.max(1, view.getUint32(28, true));
    const pixelFlags = view.getUint32(80, true);
    const fourcc = view.getUint32(84, true);
    const bits = view.getUint32(88, true);
    const levels = [];
    let offset = 128;
    if (pixelFlags & 0x4) {  // block-compressed
      const block = fourcc === 0x31545844 ? 8 : FOURCC[fourcc] ? 16 : 0;
      if (!block) return null;
      let w = width, h = height;
      for (let i = 0; i < mips; i++) {
        const size = Math.max(1, (w + 3) >> 2) * Math.max(1, (h + 3) >> 2) * block;
        if (offset + size > data.byteLength) break;
        levels.push({ data: new Uint8Array(data, offset, size), width: w, height: h });
        offset += size;
        w = Math.max(1, w >> 1);
        h = Math.max(1, h >> 1);
      }
      return levels.length ? { fourcc, levels } : null;
    }
    if (!(pixelFlags & 0x40) || (bits !== 32 && bits !== 24)) return null;  // plain pixels
    const masks = [92, 96, 100, 104].map((at) => view.getUint32(at, true));
    const shift = (mask) => { if (!mask) return -1; let s = 0; while (!(mask & 1)) { mask >>>= 1; s++; } return s; };
    const shifts = masks.map(shift);
    const bytes = bits / 8;
    let w = width, h = height;
    for (let i = 0; i < mips; i++) {
      const count = w * h;
      if (offset + count * bytes > data.byteLength) break;
      const pixels = new Uint8Array(count * 4);
      for (let p = 0; p < count; p++) {
        const at = offset + p * bytes;
        const value = bytes === 4 ? view.getUint32(at, true) : view.getUint8(at) | view.getUint8(at + 1) << 8 | view.getUint8(at + 2) << 16;
        for (let c = 0; c < 3; c++) pixels[p * 4 + c] = shifts[c] < 0 ? 0 : (value >>> shifts[c]) & 255;
        pixels[p * 4 + 3] = shifts[3] < 0 ? 255 : (value >>> shifts[3]) & 255;
      }
      levels.push({ data: pixels, width: w, height: h });
      offset += count * bytes;
      w = Math.max(1, w >> 1);
      h = Math.max(1, h >> 1);
    }
    return levels.length ? { fourcc: 0, levels } : null;
  }

  function decodeBlocks(fourcc, level) {  // DXT1, DXT3 or DXT5 to RGBA
    const { data, width, height } = level;
    const blockBytes = fourcc === 0x31545844 ? 8 : 16;
    const out = new Uint8Array(width * height * 4);
    const alpha = new Uint8Array(16), color = new Uint8Array(16);
    const across = Math.max(1, (width + 3) >> 2), down = Math.max(1, (height + 3) >> 2);
    for (let by = 0; by < down; by++) for (let bx = 0; bx < across; bx++) {
      let at = (by * across + bx) * blockBytes;
      alpha.fill(255);
      if (fourcc === 0x35545844) {  // DXT5: two alpha values and three bits per pixel
        const a0 = data[at], a1 = data[at + 1];
        const table = [a0, a1];
        for (let i = 1; i < 7; i++) table.push(a0 > a1 ? ((7 - i) * a0 + i * a1) / 7 : i < 5 ? ((5 - i) * a0 + i * a1) / 5 : i === 5 ? 0 : 255);
        const bits = data[at + 2] + data[at + 3] * 256 + data[at + 4] * 65536 + data[at + 5] * 16777216 + data[at + 6] * 4294967296 + data[at + 7] * 1099511627776;
        for (let i = 0; i < 16; i++) alpha[i] = table[Math.floor(bits / 8 ** i) % 8];
        at += 8;
      } else if (fourcc === 0x33545844) {  // DXT3: four bits per pixel
        for (let i = 0; i < 8; i++) { alpha[2 * i] = (data[at + i] & 15) * 17; alpha[2 * i + 1] = (data[at + i] >> 4) * 17; }
        at += 8;
      }
      const c0 = data[at] | data[at + 1] << 8, c1 = data[at + 2] | data[at + 3] << 8;
      const indices = (data[at + 4] | data[at + 5] << 8 | data[at + 6] << 16 | data[at + 7] << 24) >>> 0;
      for (const [c, place] of [[c0, 0], [c1, 4]]) {
        const r = (c >> 11) & 31, g = (c >> 5) & 63, b = c & 31;
        color[place] = (r << 3) | (r >> 2);
        color[place + 1] = (g << 2) | (g >> 4);
        color[place + 2] = (b << 3) | (b >> 2);
      }
      for (let k = 0; k < 3; k++) {
        if (c0 > c1 || blockBytes === 16) {
          color[8 + k] = (2 * color[k] + color[4 + k]) / 3;
          color[12 + k] = (color[k] + 2 * color[4 + k]) / 3;
        } else {
          color[8 + k] = (color[k] + color[4 + k]) / 2;
          color[12 + k] = 0;
        }
      }
      for (let py = 0; py < 4; py++) {
        const y = by * 4 + py;
        if (y >= height) break;
        for (let px = 0; px < 4; px++) {
          const x = bx * 4 + px;
          if (x >= width) continue;
          const i = py * 4 + px, c = (indices >>> (2 * i)) & 3, o = (y * width + x) * 4;
          out[o] = color[c * 4];
          out[o + 1] = color[c * 4 + 1];
          out[o + 2] = color[c * 4 + 2];
          out[o + 3] = blockBytes === 8 && c0 <= c1 && c === 3 ? 0 : alpha[i];
        }
      }
    }
    return out;
  }

  async function loadTexture(serial, id) {
    const { data, type } = await fetchBytes(`/api/craft/texture?serial=${serial}&id=${id}`);
    const texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    const dds = parseDds(data);
    let filtered = true;  // whether the texture has every mipmap level and can be minified with them
    if (dds) {
      // The game's DDS files are stored the way Unity reads them, first row at the bottom.
      const limit = gl.getParameter(gl.MAX_TEXTURE_SIZE);
      const first = dds.levels.findIndex((level) => level.width <= limit && level.height <= limit);
      const levels = first < 0 ? [] : dds.levels.slice(first);
      if (!levels.length) throw new Error("the texture is larger than this graphics card allows");
      const format = dds.fourcc && s3tc ? { DXT1: s3tc.COMPRESSED_RGBA_S3TC_DXT1_EXT, DXT3: s3tc.COMPRESSED_RGBA_S3TC_DXT3_EXT, DXT5: s3tc.COMPRESSED_RGBA_S3TC_DXT5_EXT }[FOURCC[dds.fourcc]] : null;
      if (format) {  // upload the blocks as they are; the graphics card cannot make mipmaps of these
        levels.forEach((level, i) => gl.compressedTexImage2D(gl.TEXTURE_2D, i, format, level.width, level.height, 0, level.data));
        const last = levels[levels.length - 1];
        filtered = last.width === 1 && last.height === 1;
      } else {
        const level = dds.fourcc ? { ...levels[0], data: decodeBlocks(dds.fourcc, levels[0]) } : levels[0];
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, level.width, level.height, 0, gl.RGBA, gl.UNSIGNED_BYTE, level.data);
        gl.generateMipmap(gl.TEXTURE_2D);
      }
    } else if (type.startsWith("image/")) {
      const url = URL.createObjectURL(new Blob([data], { type }));
      try {
        const image = new Image();
        image.src = url;
        await image.decode();
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);  // a picture's first row is its top
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image);
        gl.generateMipmap(gl.TEXTURE_2D);
      } finally {
        URL.revokeObjectURL(url);
      }
    } else {
      throw new Error("the texture is in a format this page cannot read");
    }
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filtered ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
    return texture;
  }

  // ---- showing a craft ------------------------------------------------------------------

  function clearScene() {
    if (!scene) return;
    for (const d of scene.draws) gl.deleteVertexArray(d.vao);
    for (const model of scene.models) {
      for (const mesh of model.meshes) {
        gl.deleteBuffer(mesh.position);
        gl.deleteBuffer(mesh.normal);
        gl.deleteBuffer(mesh.uv);
        for (const group of mesh.groups) gl.deleteBuffer(group.ibo);
      }
    }
    for (const texture of scene.textures.values()) gl.deleteTexture(texture);
    scene = null;
  }

  // ---- files the page hands over ---------------------------------------------------------

  const pickRow = document.getElementById("pickRow");
  const pick = document.getElementById("pick");
  const picker = document.getElementById("kspFiles");
  let wanted = [];  // the files the last craft view asked for

  // The files of a chosen folder, by the path the program knows them by. The player chooses the
  // KSP folder itself or its GameData folder; whatever lies outside GameData is left out.
  function folderIndex(files) {
    const index = new Map();
    let root = null, found = false;
    for (const file of files) {
      const segments = (file.webkitRelativePath || "").split("/").filter(Boolean);
      if (segments.length < 2) continue;  // a plain file, not a folder
      if (root === null) root = segments[0].toLowerCase();
      const rest = segments.slice(1);
      const path = root === "gamedata" ? ["GameData", ...rest] : rest[0].toLowerCase() === "gamedata" ? rest : null;
      if (path) { index.set(path.join("/").toLowerCase(), file); found = true; }
    }
    return { index, found };
  }

  async function fetchView() {
    const res = await fetch("/api/craft");
    const view = await res.json().catch(() => ({ error: res.statusText }));
    if (!res.ok) throw new Error(view.error || res.statusText);
    return view;
  }

  const askedFor = (view) => [...((view.wanted || {}).models || []), ...((view.wanted || {}).textures || [])];

  async function handOver(files) {
    const { index, found } = folderIndex(files);
    if (!found) {
      say("That folder has no GameData folder in it. Choose the KSP folder itself, the one that holds GameData.", "error");
      return;
    }
    const tried = new Set();
    let sent = 0, failed = 0;
    // The models come first; once they are in, the program can say which textures they use.
    for (let view = await fetchView(); ;) {
      const toSend = askedFor(view).filter((path) => index.has(path.toLowerCase()) && !tried.has(path.toLowerCase()));
      if (!toSend.length) break;
      for (const path of toSend) {  // one at a time: the program packs what it has after each
        tried.add(path.toLowerCase());
        say(`Reading the part files from the folder… ${sent + failed + 1} read.`);
        try {
          const res = await fetch(`/api/craft/file?path=${encodeURIComponent(path)}`, { method: "POST", body: index.get(path.toLowerCase()) });
          const data = await res.json().catch(() => ({}));
          if (!res.ok) throw new Error(data.error || res.statusText);
          sent++;
        } catch (err) {
          failed++;
        }
      }
      view = await fetchView();
    }
    if (!sent && !failed) {
      say("None of the files this craft needs are in that folder. Choose the KSP folder itself, the one that holds GameData.", "error");
      return;
    }
    await showCraft(failed ? ` ${failed} file(s) could not be read from the folder.` : "");
  }

  if (pick && picker) {
    pick.addEventListener("click", () => picker.click());
    picker.addEventListener("change", () => {
      const files = [...picker.files];
      picker.value = "";  // choosing the same folder again has to count as a change
      // A folder the browser reads no files from (an empty one, or a browser that cannot hand a
      // folder over) is not a cancel: a cancel fires no event. Say so instead of staying silent.
      if (!files.length) say("No files were read from that folder. Choose the KSP folder itself, the one that holds GameData.", "error");
      else handOver(files).catch((err) => say(`The files could not be read: ${err.message}`, "error"));
    });
  }

  window.showCraft = async (note = "") => {
    say("Loading the part models…");
    const view = await fetchView();
    clearScene();
    wanted = askedFor(view);
    if (pickRow) pickRow.hidden = wanted.length === 0;
    if (!view.triangles) {
      canvas.hidden = true;
      if (wanted.length) {
        say(`The part models are not in the folder this program reads (${view.folder}): it holds the part configs, not the .mu model files. Choose your KSP folder to draw the craft.${note}`, "error");
      } else if (view.missing.length) {
        say(`No model file for ${view.missing.length} of the ${view.parts.length} parts could be read in ${view.folder}, and there is none to ask for.${note}`, "error");
      } else {
        say(`There is no craft to draw yet.${note}`);
      }
      return;
    }
    canvas.hidden = false;
    const models = new Map();
    const textures = new Map();
    let unreadable = 0;
    await Promise.all([...new Set(view.parts.flatMap((p) => p.models))].map(async (id) => {
      try {
        models.set(id, uploadModel((await fetchBytes(`/api/craft/model?serial=${view.serial}&id=${id}`)).data));
      } catch (err) {
        unreadable++;
      }
    }));
    const textureIds = new Set();
    for (const model of models.values()) for (const d of model.header.draws) if (d.material.texture !== null) textureIds.add(d.material.texture);
    await Promise.all([...textureIds].map(async (id) => {
      try {
        textures.set(id, await loadTexture(view.serial, id));
      } catch (err) {
        unreadable++;  // the part is drawn grey instead
      }
    }));
    const draws = [];
    for (const part of view.parts) {
      const placed = place(part.pos, part.rot);
      for (const id of part.models) {
        const model = models.get(id);
        if (!model) continue;
        for (const d of model.header.draws) {
          const mesh = model.meshes[d.mesh], group = mesh.groups[d.group];
          draws.push({
            vao: makeVao(mesh, group), count: group.count, material: d.material,
            matrix: mul(placed, new Float32Array(d.matrix)), texture: textures.get(d.material.texture) || null,
          });
        }
      }
    }
    const lo = view.bounds.min, hi = view.bounds.max;
    const center = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, -(lo[2] + hi[2]) / 2];  // mirrored like the picture
    scene = { draws, models: [...models.values()], textures, center, radius: Math.max(0.1, Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 2) };
    fit();
    request();
    let text = `${view.parts.length} parts, ${view.triangles.toLocaleString()} triangles. Drag to turn, scroll to zoom, double-click to reset the view.`;
    let tooTall = false;
    if (view.bounds && typeof view.pad_height_limit_m === "number") {
      // What the game measures: the span of the part models the page has just drawn.
      const height = view.bounds.max[1] - view.bounds.min[1];
      text += ` The craft is ${height.toFixed(1)} m tall; the launch pad takes at most ${view.pad_height_limit_m} m.`;
      tooTall = height > view.pad_height_limit_m;
      if (tooTall) text += " The game will refuse to launch it: design it shorter.";
    }
    if (view.missing.length) text += ` No model was found for: ${view.missing.join(", ")}.`;
    if (wanted.length) text += ` ${wanted.length} model or texture file(s) are still missing: choose your KSP folder to draw the rest.`;
    if (unreadable) text += ` ${unreadable} model or texture file(s) could not be read and are left out.`;
    say(text + note, view.missing.length || wanted.length || tooTall ? "error" : "ok");
  };
})();
