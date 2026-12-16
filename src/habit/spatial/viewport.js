// Paint the actual CAD triangles. A depth buffer keeps the visible surface,
// the pick coordinates and the analytical overlays in the same projection.
function createViewport(canvas, onPin, onSelect) {
  const ctx = canvas.getContext("2d"),
    stage = $("stage"),
    labels = $("markers");
  const closeUp = {
    iso: [-2.22, 0.31],
    side: [-Math.PI / 2, 0.025],
    front: [Math.PI, 0.025],
    rear: [0, 0.025],
    top: [-Math.PI / 2, Math.PI / 2],
  };
  const unit = (v) => {
    const n = Math.hypot(...v) || 1;
    return v.map((x) => x / n);
  };
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const clamp = (x, lo = 0, hi = 1) => Math.max(lo, Math.min(x, hi));
  const square = (x) => x * x;
  const temp = document.createElement("canvas"),
    tc = temp.getContext("2d");
  const spread = {
    zone_nose: [-1, 0, 0],
    zone_wheels: [0, 0, -0.55],
    zone_rear_corners: [0.85, 0, 0],
    zone_spoiler: [0.25, 0, 0.9],
    zone_crash_cans: [-1.38, 0, -0.52],
    zone_flange_mount: [-0.85, 0, 0],
    zone_trigger_beads: [0, 0, 0.85],
    zone_fillet_gusset: [0, 0, 0.85],
    zone_pin_boss: [0.75, 0, 0],
  };
  let assembly,
    pins = [],
    writable,
    car,
    center,
    span,
    project,
    view,
    right,
    up,
    image,
    depth,
    index,
    samples;
  let yaw,
    pitch,
    zoom,
    dx,
    dy,
    frame,
    settle,
    w,
    h,
    ratio,
    fast,
    active = -1,
    offset,
    streamFrame,
    projected,
    materials;
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  function setCamera(key = "iso") {
    [yaw, pitch] = closeUp[key];
    if (!car && key === "iso") {
      yaw = -1.01;
      pitch = 0.33;
    }
    zoom = 1;
    dx = dy = 0;
    $("angle").textContent = document.querySelector('[data-camera="' + key + '"]').textContent;
    draw();
  }
  function load(model, marks, editable, reset = false) {
    // A queued flow frame still owns the previous assembly’s projected zones.
    cancelAnimationFrame(streamFrame);
    const changed = model !== assembly;
    assembly = model;
    pins =
      model.assembly_id === "cx5_aero_vehicle"
        ? [
            ...marks,
            { readout: "Crash cans", point_mm: [225, -460, 465], zone_id: "zone_crash_cans", internal: true },
          ]
        : marks;
    writable = editable;
    active = -1;
    car = model.assembly_id === "cx5_aero_vehicle";
    if (changed) {
      const { bbox_min_mm: min, bbox_max_mm: max } = model.topology;
      center = min.map((v, i) => (v + max[i]) / 2);
      span = Math.max(...sub(max, min));
      materials = new Uint8Array(model.faces.length);
      model.shell_face_ranges.forEach(([from, to], i) => materials.fill(i, from, to));
      $("streamlines").parentElement.hidden = !model.streamlines.length;
    }
    if (reset || !zoom) {
      $("explode").value = 0;
      $("amount").value = "0%";
      $("showPins").checked = true;
      for (const name of ["streamlines", "wireframe", "heatmap"]) $(name).checked = false;
      setCamera();
    }
    labels.replaceChildren(
      ...pins.map((pin, i) => {
        const b = document.createElement(pin.readout ? "div" : "button");
        if (pin.readout) {
          b.className = "marker readout";
          if (pin.internal) {
            b.textContent = pin.readout;
            b.hidden = true;
            return b;
          }
          b.innerHTML = esc(pin.readout) + ' <b class="' + pin.quality + '">' + esc(pin.value) + "</b>";
          return b;
        }
        b.className = "marker";
        b.innerHTML = '<span class="num">' + (i + 1) + "</span><span>" + esc(zone(pin.zone_id)) + "</span>";
        b.addEventListener("click", () => onSelect(i));
        b.onpointerenter = () => highlight(i);
        b.onpointerleave = () => highlight(-1);
        return b;
      }),
    );
    draw();
  }
  function highlight(i) {
    active = i;
    [...labels.children].forEach((el, n) => el.classList.toggle("active", i === n));
    document.querySelectorAll(".pin").forEach((el, n) => el.classList.toggle("active", i === n));
  }
  function setup() {
    const cy = Math.cos(yaw),
      sy = Math.sin(yaw),
      cp = Math.cos(pitch),
      sp = Math.sin(pitch);
    view = [cp * cy, cp * sy, sp];
    right = [-sy, cy, 0];
    up = cross(view, right);
    const spreadBy = Number($("explode").value) / 100;
    offset = {};
    for (const z of assembly.zones)
      offset[z.zone_id] = (spread[z.zone_id] || [0, 0, 0]).map((x) => x * span * 0.18 * spreadBy);
    // Fit the projected bounds, leaving space for callouts and controls.
    const perspective = span * 3.35;
    function projectLocal(p, zone) {
      let q = sub(p, center);
      if (zone && spreadBy) {
        const d = offset[zone];
        q = [q[0] + d[0], q[1] + d[1], q[2] + d[2]];
      }
      const inv = 1 / (1 - dot(q, view) / perspective);
      return [dot(q, right) * inv, -dot(q, up) * inv, inv];
    }
    let x0 = Infinity,
      y0 = Infinity,
      x1 = -Infinity,
      y1 = -Infinity;
    for (const p of assembly.vertices_mm) {
      const [x, y] = projectLocal(p);
      x0 = Math.min(x0, x);
      x1 = Math.max(x1, x);
      y0 = Math.min(y0, y);
      y1 = Math.max(y1, y);
    }
    const compact = h < 470;
    const scale =
      (zoom *
        Math.min(
          (w * (compact ? 0.83 : 0.81)) / Math.max(x1 - x0, span * 0.66),
          ((h - (compact ? 88 : 188)) * 0.78) / Math.max(y1 - y0, span * 0.5),
        )) /
      (1 + 0.27 * spreadBy);
    const cx = (w + dx * 2 - scale * (x0 + x1)) / 2,
      cy0 = (h + dy * 2 - scale * (y0 + y1)) / 2 - (compact ? 0 : 4);
    project = (p, z) => {
      const [x, y, d] = projectLocal(p, z);
      return [cx + scale * x, cy0 + scale * y, d];
    };
    projected = assembly.vertices_mm.map((p) => project(p));
    if (spreadBy) projected = null;
  }
  function shadow() {
    if (pitch < 0 || +$("explode").value > 0) return;
    const [x, y] = center,
      z = assembly.topology.bbox_min_mm[2];
    function shade(px, py, a, b, opacity) {
      const origin = project([px, py, z]),
        u = sub(project([px + a, py, z]), origin),
        v = sub(project([px, py + b, z]), origin);
      ctx.save();
      ctx.transform(u[0], u[1], v[0], v[1], origin[0], origin[1]);
      const grad = ctx.createRadialGradient(0, 0, 0, 0, 0, 1);
      grad.addColorStop(0, "rgba(13,18,22," + opacity + ")");
      grad.addColorStop(0.58, "rgba(23,28,32," + opacity * 0.54 + ")");
      grad.addColorStop(1, "rgba(25,35,42,0)");
      ctx.fillStyle = grad;
      ctx.fillRect(-1, -1, 2, 2);
      ctx.restore();
    }
    shade(x, y, 0.65 * span, car ? 1550 : span * 0.38, 0.29);
    if (car) {
      shade(x, y, 2470, 1180, 0.48);
      for (const axle of [910, 3610]) for (const side of [-820, 820]) shade(axle, side, 490, 280, 0.82);
    }
  }

  // Studio materials use millimeter coordinates, so trim and highlights
  // follow the loft when its parameters, camera or orientation change.
  const rgb = (r, g, b) => (clamp(r, 0, 255) << 16) | (clamp(g, 0, 255) << 8) | clamp(b, 0, 255);
  const steel = (q) => rgb(q * 0.96, q * 0.99, q * 1.03);
  function wheel(x, y, z, light) {
    const u = x - (x < 2200 ? 910 : 3610),
      v = z - 345;
    const r = Math.sqrt(u * u + v * v);
    let a = Math.atan2(v, u);
    if (r > 246 || y < 895) {
      const rim = r > 251 && r < 255 ? 12 : r > 284 && r < 290 ? -6 : 0;
      const tread = r > 329 ? Math.cos(a * 104) * 4 + (y % 42 < 5 ? -6 : 0) : 0;
      return steel(22 + light * 37 + rim + tread - (r > 320 ? 10 : 0));
    }
    const glint = 185 + 60 * Math.cos(a - 0.7);
    if (r > 221) return steel(r > 236 ? glint * 0.55 : glint);
    if (r < 33) return steel(r < 25 ? 65 + light * 20 : glint);
    if (r < 70) return steel(Math.cos(5 * a) > 0.68 && r > 40 && r < 58 ? 47 : glint * 0.83);
    const spoke = Math.abs(Math.sin(5 * a + 0.001 * r));
    if (spoke < 0.15 || Math.abs(spoke - 0.37) < 0.118 || (r < 103 && spoke < 0.45))
      return steel(glint * (spoke < 0.2 ? 1 : 0.77));
    return steel(r < 163 ? 62 + v * 0.12 : 26 + light * 10);
  }
  const isWheel = (shell) => shell >= 1 && shell <= 4;
  function bodyPaint(x, y, z, nx, ny, nz, light, shell, map) {
    y = Math.abs(y);
    if (isWheel(shell)) return wheel(x, y, z, light);
    if (shell === 6 || shell === 7) return steel(86 + 98 * light);
    if (shell >= 8 && (z < 1013 || nx > 0.55)) return steel(nx > 0.55 ? 125 : 35);
    const axle = Math.min(Math.abs(x - 910), Math.abs(x - 3610));
    const radius = Math.sqrt(axle * axle + square(Math.max(0, z - 345)));
    if ((radius < 420 && y > 625 && z < 780) || z < 253 || (x > 4410 && z < 412))
      return steel((radius < 382 ? 14 : 30) + light * 23);
    const gleam = clamp(1 - Math.abs(nz - 0.38) * 4);
    const glassColor = () => {
      const sky = clamp((z - 1040) / 485);
      const band = clamp(1 - Math.abs(z - 1220 - 0.22 * (y - 670) - 0.068 * (x - 2600)) / 130);
      const reflection = clamp((y - 160) / 630) * band * band * 24;
      const tint = 20 + light * 18 + sky * 41 + reflection + gleam * 31;
      return rgb(tint * 0.86, tint * 0.99, tint * 1.08);
    };
    if (shell === 0) {
      // Raked windscreen and inset side glazing, with bright window surrounds.
      const wind = Math.min(
        x - 1375 - 0.00014 * y * y,
        2115 - 0.00011 * y * y - x,
        755 - (x - 1390) * 0.16 - y,
        z - 975,
      );
      if (wind > 0) return wind < 14 ? 0x20242a : glassColor();
      const sill = 973 + (x - 1410) * 0.063;
      const windowTop = 1535 - 0.000083 * square(x - 2790);
      const side = Math.min(
        z - sill,
        windowTop - z,
        0.69 * (x - 1485) - (z - 975) * 0.84,
        0.55 * (3910 - x) - 0.86 * (z - 1120),
        0.43 * (3970 - x) - 0.13 * (z - 1120),
        y - 630,
      );
      if (x > 1420 && x < 4050 && y > 630 && side > -6) {
        if (side < 3) return steel(184 + 45 * light);
        if (
          side < 17 ||
          Math.abs(x - 2480 - (z - 1220) * 0.16) < 57 ||
          Math.abs(x - 3390 + (z - 1220) * 0.26) < 31
        )
          return 0x24262b;
        return glassColor();
      }
      if (x > 3995 && x < 4340 && y < 660 && z > 1125) return glassColor();
      if (y > 820 && x > 1320 && x < 3500 && z < 1175) {
        const d = Math.min(
          Math.abs(x - 1379 - 0.0002 * square(z - 656)),
          Math.abs(x - 2466 - 0.045 * (z - 940)),
          Math.abs(x - 3340 - 0.00046 * square(z - 476)),
        );
        if (d < 4 || Math.abs(z - 280) < 4) return 0x511019;
        const handle = Math.min(Math.abs(x - 2280), Math.abs(x - 3210));
        if (handle < 84 && Math.abs(z - sill + 92) < 15 * Math.sqrt(1 - square(handle / 84)))
          return z < sill - 94 ? 0x530d19 : 0xf48181;
      }
      if (x < 522) {
        const height = z + 0.85 * assembly.parameters.hood_lip_drop_mm;
        const grille = Math.min(
          530 - y,
          667 - height,
          height - 336 - y * y * 0.00031,
          522 - y + 0.22 * (height - 604),
        );
        if (grille > -16 && x < 100) {
          if (grille < 0) return steel(165 + 55 * light);
          const emblem = square(y / 78) + square((height - 542) / 59);
          if ((emblem < 1 && emblem > 0.65) || (emblem < 0.84 && Math.abs(height - 512 - y * 0.58) < 9))
            return steel(210);
          return steel(23 + ((height + (y % 34 < 17 ? 0 : 10)) % 20 < 4 ? 25 : 0));
        }
        if (y < 538 && height < 314 && height > 246 && x < 90) return 0x212327;
        const lampTop = 676 + 0.305 * x;
        const lampBottom = lampTop - 86 + Math.max(0, x - 126) * 0.42;
        if (y > 505 && height < lampTop && height > lampBottom && x < 316) {
          const ring = square((y - 674) / 61) + square((height - lampTop + 43) / 32);
          if (lampTop - height < 13 || (ring > 0.48 && ring < 0.92)) return 0xf1f7fd;
          return steel(41 + light * 55);
        }
        if (
          y > 610 &&
          y < 751 - (height - 270) * 0.11 &&
          height > 264 &&
          height < 416 + 0.47 * (y - 660) &&
          x < 167
        )
          return height > 357 && height < 372 ? 0xdde0e2 : 0x25252a;
      }
      if (x > 4050 && y > 522 && z > 827 + 0.11 * (x - 4100) && z < 969 - 0.09 * (x - 4100))
        return z > 913 ? 0xff4752 : 0x740c1c;
      if (x < 1400 && x > 315 && y > 545 && Math.abs(y - 601 - 0.1 * (x - 315)) < 4 && z > 815)
        return 0x600d17;
    }
    // Metallic base coat and two long strip lights.
    const facing = nx * view[0] + ny * view[1] + nz * view[2];
    const reflection = 2 * facing * nz - view[2];
    const ribbon = Math.pow(clamp(1 - Math.abs(reflection - 0.46) * 1.48), 5);
    const rim = Math.pow(1 - clamp(facing), 3);
    const hood =
      x < 1410 && y > 400 && z > 765 ? 32 * clamp(1 - Math.abs(y - 575 - 0.09 * (x - 315)) / 125) : 0;
    const spec = 64 * ribbon + 74 * rim + 27 * gleam + 14 * clamp(nz) + hood;
    const energy = clamp(0.13 + 0.93 * light + 0.18 * reflection + 0.08 * Math.cos((x + 450) * 0.002));
    if (map) return steel(105 + energy * 70 + spec);
    return rgb(59 + 137 * energy + spec, 3 + 7 * energy + spec * 0.79, 14 + 13 * energy + spec * 0.82);
  }

  function triangle(i) {
    const f = assembly.faces[i],
      zone = assembly.face_zones[i];
    return projected
      ? [projected[f[0]], projected[f[1]], projected[f[2]]]
      : f.map((j) => project(assembly.vertices_mm[j], zone));
  }
  function rasterize() {
    const W = temp.width,
      H = temp.height;
    const n = W * H;
    if (!image || image.width !== W || image.height !== H) {
      image = tc.createImageData(W, H);
      depth = new Float32Array(n);
      index = new Int32Array(n);
      samples = new Float32Array(n * 2);
    }
    depth.fill(0);
    index.fill(-1);
    image.data.fill(0);
    for (let i = 0; i < assembly.faces.length; i++) {
      const [a, b, c] = triangle(i);
      const ax = a[0] * ratio,
        ay = a[1] * ratio,
        bx = b[0] * ratio,
        by = b[1] * ratio,
        cx = c[0] * ratio,
        cy = c[1] * ratio;
      const det = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
      if (Math.abs(det) < 0.0001) continue;
      const x0 = Math.max(0, Math.floor(Math.min(ax, bx, cx))),
        x1 = Math.min(W - 1, Math.ceil(Math.max(ax, bx, cx)));
      const y0 = Math.max(0, Math.floor(Math.min(ay, by, cy))),
        y1 = Math.min(H - 1, Math.ceil(Math.max(ay, by, cy)));
      for (let y = y0; y <= y1; y++) {
        let k = y * W + x0;
        for (let x = x0; x <= x1; x++, k++) {
          const u = ((by - cy) * (x + 0.5 - cx) + (cx - bx) * (y + 0.5 - cy)) / det;
          if (u < -0.00001) continue;
          const v = ((cy - ay) * (x + 0.5 - cx) + (ax - cx) * (y + 0.5 - cy)) / det;
          if (v < -0.00001 || u + v > 1.00001) continue;
          const d = a[2] * u + b[2] * v + c[2] * (1 - u - v);
          if (d <= depth[k]) continue;
          depth[k] = d;
          index[k] = i;
          samples[k * 2] = (a[2] * u) / d;
          samples[k * 2 + 1] = (b[2] * v) / d;
        }
      }
    }
    const m = assembly,
      pixels = image.data,
      map = $("heatmap").checked,
      wire = $("wireframe").checked;
    for (let k = 0; k < n; k++) {
      const i = index[k];
      if (i < 0) continue;
      const f = m.faces[i],
        u = samples[k * 2],
        v = samples[k * 2 + 1],
        t = 1 - u - v;
      const a = m.normals[f[0]],
        b = m.normals[f[1]],
        c = m.normals[f[2]];
      let nx = a[0] * u + b[0] * v + c[0] * t,
        ny = a[1] * u + b[1] * v + c[1] * t,
        nz = a[2] * u + b[2] * v + c[2] * t;
      const length = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1;
      nx /= length;
      ny /= length;
      nz /= length;
      const light = clamp(0.26 + 0.59 * nz - 0.26 * nx + 0.24 * (view[0] * nx + view[1] * ny));
      let color;
      if (car) {
        const q = m.vertices_mm[f[0]],
          r = m.vertices_mm[f[1]],
          s = m.vertices_mm[f[2]];
        color = bodyPaint(
          q[0] * u + r[0] * v + s[0] * t,
          q[1] * u + r[1] * v + s[1] * t,
          q[2] * u + r[2] * v + s[2] * t,
          nx,
          ny,
          nz,
          light,
          materials[i],
          map,
        );
      } else {
        color = steel(72 + 149 * light + 22 * Math.sin(nz * 10 + ny * 3));
      }
      // Show wheel spill on the arch and in the wake, keeping the rims and tires neutral.
      if (map && !(car && isWheel(materials[i]))) {
        const q = m.vertex_colors_rgb[f[0]],
          r = m.vertex_colors_rgb[f[1]],
          s = m.vertex_colors_rgb[f[2]],
          // Preserve reflections and trim without tinting the measured field red.
          detail = car ? (color >> 8) & 255 : 0,
          l = car ? 110 + 0.58 * detail : 173 + 82 * light,
          highlight = car ? Math.max(0, detail - 168) * 0.68 : 0;
        color = rgb(
          highlight + l * (q[0] * u + r[0] * v + s[0] * t),
          highlight + l * (q[1] * u + r[1] * v + s[1] * t),
          highlight + l * (q[2] * u + r[2] * v + s[2] * t),
        );
      }
      const shade = wire && (index[k - 1] !== i || index[k - W] !== i) ? 0.29 : 1;
      pixels[k * 4] = (color >> 16) * shade;
      pixels[k * 4 + 1] = ((color >> 8) & 255) * shade;
      pixels[k * 4 + 2] = (color & 255) * shade;
      pixels[k * 4 + 3] = 255;
    }
    tc.putImageData(image, 0, 0);
  }

  function pick(e) {
    if (!assembly || !index || frame) return null;
    const rect = canvas.getBoundingClientRect(),
      x = e.clientX - rect.left,
      y = e.clientY - rect.top;
    const k = Math.floor(y * ratio) * temp.width + Math.floor(x * ratio);
    const i = index?.[k];
    if (i == null || i < 0 || !assembly.faces[i]) return null;
    // Recover the exact click within the frontmost face, including perspective.
    const [a, b, c] = triangle(i);
    const det = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1]);
    const u = ((b[1] - c[1]) * (x - c[0]) + (c[0] - b[0]) * (y - c[1])) / det;
    const v = ((c[1] - a[1]) * (x - c[0]) + (a[0] - c[0]) * (y - c[1])) / det;
    const d = a[2] * u + b[2] * v + c[2] * (1 - u - v);
    const weights =
      Math.min(u, v, 1 - u - v) >= 0
        ? [(a[2] * u) / d, (b[2] * v) / d]
        : [samples[2 * k], samples[2 * k + 1]];
    const [p, q, r] = assembly.faces[i];
    const mix = (m, n, o) => weights[0] * m + weights[1] * n + (1 - weights[0] - weights[1]) * o;
    const interp = (arr) => arr[p].map((m, j) => mix(m, arr[q][j], arr[r][j]));
    const values = assembly.vertex_scalars;
    return {
      zone_id: assembly.face_zones[i],
      point_mm: interp(assembly.vertices_mm).map((t) => +t.toFixed(3)),
      normal: unit(interp(assembly.normals)),
      local_scalar: mix(values[p], values[q], values[r]),
    };
  }
  function markers() {
    labels.hidden = !$("showPins").checked;
    if (labels.hidden) return;
    const occupied = [],
      small = w < 530 || h < 450;
    const controls = $("mapMode");
    const head = controls.hidden ? stage.querySelector(".sceneHead") : controls;
    const topEdge = head.getBoundingClientRect().bottom - stage.getBoundingClientRect().top + 4;
    const bottomEdge = stage.querySelector(".viewFooter").offsetTop - 4;
    pins.forEach((p, i) => {
      const b = labels.children[i];
      const [x, y] = project(p.point_mm, p.zone_id);
      b.hidden = (p.internal && +$("explode").value === 0) || x < 0 || y < 0 || x > w || y > h;
      if (b.hidden) return;
      const width = b.offsetWidth / 2 + 5,
        height = b.offsetHeight / 2 + 4;
      const down =
        p.internal ||
        (!p.readout &&
          ["zone_wheels", "zone_rear_corners", "zone_arm_web", "zone_trigger_beads"].includes(p.zone_id));
      const sign = x < w * 0.46 ? -1 : 1;
      let tx = clamp(x + sign * (small ? 24 : 62), width + 5, w - width - 5);
      const top = topEdge + height,
        bottom = bottomEdge - height;
      const line = small ? 48 : clamp(h * 0.145, 78, 146);
      if (p.zone_id === "zone_wheels") tx = clamp(x + sign * w * (small ? 0.3 : 0.185), width, w - width);
      if (p.readout && small) tx = clamp(x + sign * w * 0.18, width + 5, w - width - 5);
      let ty = clamp(y + (down ? line : -line), top, bottom);
      // Keep adjacent labels legible even after orbiting to an end view.
      const overlap = () =>
        occupied.some((box) => Math.abs(box[0] - tx) < box[2] + width && Math.abs(box[1] - ty) < 2 * height);
      if (overlap()) {
        for (let j = 1; j < 18 && overlap(); j++) {
          const delta = Math.ceil(j / 2) * (j % 2 ? 1 : -1);
          ty = clamp(y + (down ? line : -line) + delta * height * 2.1, top, bottom);
          if (j === 9) tx = clamp(x - sign * (width + 36), width, w - width);
        }
      }
      occupied.push([tx, ty, width]);
      b.style.left = tx + "px";
      b.style.top = ty + "px";
      const targets = [[x, y]];
      if (p.internal) targets.push(project([225, 460, 465], p.zone_id));
      for (const [x, y] of targets) {
        ctx.beginPath();
        ctx.moveTo(x, y);
        ctx.lineTo(tx, ty);
        ctx.strokeStyle = "#ffffff97";
        ctx.lineWidth = 2.5;
        ctx.stroke();
        ctx.strokeStyle = "#33383d";
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(x, y, active === i ? 7 : 5, 0, Math.PI * 2);
        ctx.fillStyle = "#e72338";
        ctx.fill();
        ctx.strokeStyle = "white";
        ctx.lineWidth = 2;
        ctx.stroke();
      }
    });
  }
  // Each streamline has its own samples. Interpolate along the path, including
  // the moving particle, so a detached wake does not recolor the whole car.
  const palette = [
    [0, 50, 154],
    [13, 147, 224],
    [0, 165, 159],
    [238, 137, 9],
    [223, 51, 20],
    [172, 13, 26],
  ];
  function flowColor(value) {
    const u = clamp(value * 8, 0, palette.length - 1);
    const i = Math.min(Math.floor(u), palette.length - 2);
    return (
      "rgb(" +
      palette[i]
        .map((channel, j) => Math.round(channel + (palette[i + 1][j] - channel) * (u - i)))
        .join(",") +
      ")"
    );
  }
  function composite(time) {
    ctx.clearRect(0, 0, w, h);
    shadow();
    ctx.drawImage(temp, 0, 0, w, h);
    const flow = $("streamlines").checked && assembly.streamlines.length;
    if (flow) {
      for (const ribbon of assembly.streamlines) {
        const pts = ribbon.points_mm.map((p) => project(p, ribbon.zone_origin));
        const levels = ribbon.turbulence_scalars;
        ctx.save();
        ctx.lineCap = "round";
        ctx.lineWidth = 1.65;
        ctx.globalAlpha = 0.82;
        for (let j = 1; j < pts.length; j++) {
          const [x0, y0] = pts[j - 1],
            [x1, y1] = pts[j];
          ctx.beginPath();
          ctx.moveTo(x0, y0);
          ctx.lineTo(x1, y1);
          ctx.strokeStyle = flowColor((levels[j - 1] + levels[j]) / 2);
          ctx.stroke();
        }
        ctx.restore();
        const u = ((time / 3400) % 1) * (pts.length - 1),
          i = Math.floor(u),
          t = u - i;
        const [x, y] = pts[i],
          [x2, y2] = pts[i + 1];
        ctx.beginPath();
        ctx.arc(x + (x2 - x) * t, y + (y2 - y) * t, 2.6, 0, Math.PI * 2);
        ctx.fillStyle = flowColor(levels[i] * (1 - t) + levels[i + 1] * t);
        ctx.fill();
      }
    }
    markers();
    if (flow && !reduced.matches && !$("dialog").open) streamFrame = requestAnimationFrame(composite);
  }
  function paint() {
    frame = 0;
    cancelAnimationFrame(streamFrame);
    if (!assembly) return;
    w = stage.clientWidth;
    h = stage.clientHeight;
    if (!w || !h) return;
    const dpi = Math.min(2, window.devicePixelRatio || 1);
    if (canvas.width !== Math.round(w * dpi) || canvas.height !== Math.round(h * dpi)) {
      canvas.width = Math.round(w * dpi);
      canvas.height = Math.round(h * dpi);
    }
    ctx.setTransform(dpi, 0, 0, dpi, 0, 0);
    ratio = Math.min(fast ? 0.88 : 2, Math.sqrt(4200000 / (w * h)));
    const W = Math.round(w * ratio),
      H = Math.round(h * ratio);
    if (temp.width !== W || temp.height !== H) {
      temp.width = W;
      temp.height = H;
    }
    setup();
    rasterize();
    composite(performance.now());
  }
  function draw(moving = false) {
    fast = moving;
    if (!frame) frame = requestAnimationFrame(paint);
    clearTimeout(settle);
    if (moving) settle = setTimeout(() => draw(), 125);
  }
  function magnify(factor, moving = false) {
    zoom = clamp(zoom * factor, 0.48, 4);
    draw(moving);
  }
  function orbit(x, y) {
    yaw -= x;
    pitch = clamp(pitch + y, -1.54, 1.54);
    $("angle").textContent = "Custom";
    draw(true);
  }
  const fingers = new Map();
  let down, dragged, distance;
  const gap = () => {
    const [a, b] = [...fingers.values()];
    return Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY);
  };
  canvas.onpointerdown = (e) => {
    if (e.button !== 0) return;
    canvas.setPointerCapture(e.pointerId);
    fingers.set(e.pointerId, e);
    down = e;
    dragged = fingers.size > 1;
    if (dragged) distance = gap();
    $("hoverZone").hidden = true;
  };
  canvas.onpointermove = (e) => {
    const prev = fingers.get(e.pointerId),
      tip = $("hoverZone");
    if (!prev) {
      if (e.pointerType === "touch" || !writable) return;
      const hit = pick(e);
      tip.hidden = !hit;
      if (hit) {
        tip.textContent = zone(hit.zone_id);
        tip.style.left = Math.min(w - tip.offsetWidth - 4, e.offsetX + 13) + "px";
        tip.style.top = Math.max(0, e.offsetY - 35) + "px";
      }
      return;
    }
    fingers.set(e.pointerId, e);
    if (fingers.size > 1) {
      const next = gap();
      magnify(next / (distance || next || 1), true);
      distance = next;
      return;
    }
    if (!dragged && Math.hypot(e.clientX - down.clientX, e.clientY - down.clientY) < 4) return;
    dragged = true;
    const x = e.clientX - prev.clientX,
      y = e.clientY - prev.clientY;
    if (e.shiftKey) {
      dx += x;
      dy += y;
      draw(true);
    } else orbit(x * 0.008, y * 0.008);
  };
  canvas.onpointerleave = () => {
    $("hoverZone").hidden = true;
  };
  canvas.onpointercancel = (e) => {
    fingers.delete(e.pointerId);
    dragged = true;
  };
  canvas.onpointerup = (e) => {
    if (!fingers.delete(e.pointerId) || dragged || !writable) return;
    // A click can immediately follow a reset, before the queued redraw.
    if (frame) {
      cancelAnimationFrame(frame);
      paint();
    }
    const hit = pick(e);
    if (hit) onPin(hit);
  };
  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      magnify(Math.exp(-e.deltaY * 0.0016), true);
    },
    { passive: false },
  );
  canvas.onkeydown = (e) => {
    if (e.key.startsWith("Arrow")) {
      orbit(
        { ArrowLeft: -0.15, ArrowRight: 0.15 }[e.key] || 0,
        { ArrowUp: 0.11, ArrowDown: -0.11 }[e.key] || 0,
      );
    } else if (e.key === "Home") setCamera();
    else if (["+", "=", "-"].includes(e.key)) magnify(e.key === "-" ? 1 / 1.2 : 1.2);
    else return;
    e.preventDefault();
  };
  $("in").onclick = () => magnify(1.22);
  $("out").onclick = () => magnify(1 / 1.22);
  $("reset").onclick = () => setCamera();
  for (const b of document.querySelectorAll("[data-camera]")) b.onclick = () => setCamera(b.dataset.camera);
  function syncView() {
    const map = $("heatmap").checked,
      flow = $("streamlines").checked;
    $("paint").setAttribute("aria-pressed", String(!map && !flow));
    $("analysisView").setAttribute("aria-pressed", String(map && (!car || flow)));
    $("legend").hidden = !map && !flow;
    $("legend").title = car ? "Pressure and turbulence" : "Stress";
    $("analysisView").textContent = car ? "CFD + airflow" : "FEA map";
    $("paint").textContent = car ? "Paint" : "Metal";
  }
  function analysis(on) {
    $("heatmap").checked = on;
    $("streamlines").checked = on && car;
    syncView();
    draw();
  }
  $("paint").onclick = () => analysis(false);
  $("analysisView").onclick = () => analysis(true);
  $("layers").oninput = () => {
    syncView();
    $("amount").textContent = $("explode").value + "%";
    draw($("explode").matches(":active"));
  };
  $("dialog").addEventListener("close", () => draw());
  new ResizeObserver(() => draw()).observe(stage);
  return { load, highlight, analysis };
}
