const $ = (id) => document.getElementById(id);
const esc = (v) =>
  String(v ?? "").replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
  );
const art = {
  clip: "M20 11l-9 9a6 6 0 0 1-8.5-8.5l9-9a4 4 0 0 1 5.7 5.7l-9 9a2 2 0 0 1-2.85-2.85L14 5.8",
  film: "M3 5h12v14H3zM15 10l6-4v12l-6-4",
  external: "M5 19L19 5M6 5h13v13",
  down: "M6 9l6 6 6-6",
  chev: "M9 6l6 6-6 6",
  right: "M4 12h16m-7-7 7 7-7 7",
  left: "M20 12H4m7-7-7 7 7 7",
  gear: "M10 3l.5-1h3l.8 2.5 2 .9 2.5-1.1 2 2.4-1.2 2.4.8 1.9 2.1.8-.4 3-2.4.5-1 1.8.8 2.2-2.6 1.7-2.1-1.5-2 .4-1.3 2.1-3-.7-.3-2.4-1.8-1.3-2.4.6-1.4-2.7 1.6-2-.2-2.1-1.9-1.5 1-2.9h2.5l1.3-1.6-.3-2.3 2.8-1z M15.5 12a3.5 3.5 0 1 1-7 0 3.5 3.5 0 0 1 7 0",
  help: "M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M9 9a3 3 0 1 1 4.5 2.6q-1.5.8-1.5 2.2M12 17v.1",
  cube: "M12 2l9 5v10l-9 5-9-5V7zM3 7l9 5 9-5M12 12v10",
  expand: "M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6",
  collapse: "M9 3v6H3m12-6v6h6m0 6h-6v6M3 15h6v6",
  sliders:
    "M3 7h4m5 0h9M3 17h9m5 0h4M12 7a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0m5 10a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0",
  minus: "M5 12h14",
  plus: "M5 12h14M12 5v14",
  x: "M6 6l12 12M6 18 18 6",
  check: "M4 12l5 5L20 6",
  layers: "M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5",
  reset: "M3 4v6h6M3 10a9 9 0 1 1 1 7",
  camera:
    "M3 7h3l2-3h8l2 3h3q1.5 0 1.5 2v9q0 2-2 2h-17q-2 0-2-2V9Q1.5 7 3 7M16 13a4 4 0 1 1-8 0 4 4 0 1 1 8 0",
  wave: "M2 10v4m4-8v12m4-15v18m4-14v10m4-12v14m4-9v4",
  pointer: "M4 3l16 7-7 2.5L10 20zM13 13l7 7",
  mouse: "M5 9a7 7 0 0 1 14 0v6a7 7 0 0 1-14 0zM12 6v4",
  orbit: "M8 6C-5 9 3 18 15 16m1-10c9 2 8 8 1 10m-4-4 4 4-4 4M14 9a2 2 0 1 1-4 0 2 2 0 1 1 4 0",
  download: "M12 3v13m-5-5 5 5 5-5M4 17v4h16v-4",
  edit: "M4 20l5-1L21 7l-4-4L5 15zM14 6l4 4",
  car: "M3 11l3-6h12l3 6 1 2v6h-3v-2H5v2H2v-6zM3 11h18M5 14h2m10 0h2",
  stop: "M6 6h12v12H6z",
  file: "M5 2h9l5 5v15H5zM14 2v6h5M9 13h6m-6 4h6",
};
const icon = (name) =>
  '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="' +
  art[name] +
  '"/></svg>';
document.querySelectorAll("[data-icon]").forEach((el) => (el.outerHTML = icon(el.dataset.icon)));
const boot = JSON.parse($("spatial-bootstrap").textContent);
if (!boot.initial_campaign) {
  $("stage").textContent = "Open Habit Spatial through the local Habit server to load a model.";
  return;
}
const CX = "cx5_aero_vehicle",
  CAN = "axial_crash_can",
  BRACKET = "cantilever_actuator_bracket",
  WIN = "habit_coupled_swarm";
const examples = {
  [CX]: {
    name: "Mazda CX-5",
    description: "Whole-car aerodynamics",
    metric: "Drag coefficient",
    unit: "",
    goal: "Reduce drag",
    ...boot.examples[CX],
  },
  [CAN]: {
    name: "Bumper crash can",
    description: "Impact energy absorption",
    metric: "Energy absorbed",
    unit: " kJ",
    goal: "Absorb more energy",
    ...boot.examples[CAN],
  },
  [BRACKET]: {
    name: "Actuator bracket",
    description: "Weight and stiffness",
    metric: "Mass",
    unit: " g",
    goal: "Reduce mass",
    ...boot.examples[BRACKET],
  },
};
const zone = (id) =>
  ({
    zone_nose: "Hood lip",
    zone_wheels: "Wheel curtain",
    zone_rear_corners: "Rear diffuser",
    zone_spoiler: "Rear spoiler",
    zone_chassis: "Cabin & floor",
    zone_crash_cans: "Crash cans",
    zone_crush_tube: "Crush tube",
    zone_trigger_beads: "Trigger beads",
    zone_flange_mount: "Mounting flange",
    zone_arm_web: "Arm web",
    zone_fillet_gusset: "Root gusset",
    zone_pin_boss: "Pin boss",
  })[id] || id;
const catalog = boot.assemblies;
let aid = boot.initial_campaign.assembly_id,
  base = boot.initial_campaign.regimes.baseline.assembly;
let campaign = null,
  critique = null,
  regime = WIN,
  step = 1,
  busy = false,
  pins = [],
  preview = null;
let mode = "auto",
  apiKey = "",
  locked = false,
  fastTier = false,
  changed = false,
  notifyTimer;
const current = () => examples[aid];
const spec = () => catalog.find((a) => a.assembly_id === aid);
const model = () => preview || (step === 1 ? base : campaign.regimes[regime].assembly);
const viewport = createViewport($("cadCanvas"), addPin, selectPin);
const dialog = $("dialog");
dialog.setAttribute("aria-labelledby", "dialogTitle");
function show(title, html) {
  $("dialogTitle").textContent = title;
  $("dialogBody").innerHTML = html;
  dialog.showModal();
  dialog.scrollTop = 0;
}
$("close").onclick = () => dialog.close();
dialog.onclick = (e) => {
  if (e.target === dialog && !dialog.matches(":hover")) dialog.close();
};
function notify(text) {
  clearTimeout(notifyTimer);
  $("status").textContent = text;
  $("status").hidden = false;
  notifyTimer = setTimeout(() => ($("status").hidden = true), 5200);
}
async function post(endpoint, payload) {
  const body = JSON.stringify(payload);
  if (new Blob([body]).size > 4194304)
    throw Error("This recording is too large. Remove an attachment or make a shorter recording.");
  const res = await fetch("/api/spatial/" + endpoint, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body,
  });
  const data = await res.json();
  if (!res.ok || data.error) throw Error(data.error || "Habit couldn’t finish the request. Try again.");
  return data;
}
function closeMenus() {
  document.querySelectorAll(".popover").forEach((el) => (el.hidden = true));
  document.querySelectorAll("[data-menu]").forEach((el) => el.setAttribute("aria-expanded", "false"));
}
for (const button of document.querySelectorAll("[data-menu]")) {
  button.setAttribute("aria-controls", button.dataset.menu);
  button.onclick = () => {
    const menu = $(button.dataset.menu),
      open = menu.hidden;
    closeMenus();
    menu.hidden = !open;
    button.setAttribute("aria-expanded", String(open));
    if (open && menu.id === "zones") menu.scrollIntoView({ block: "nearest" });
  };
}
document.addEventListener("click", (e) => {
  if (!e.target.closest("[data-menu], #layers")) closeMenus();
});
document.addEventListener("keydown", (e) => {
  if (e.key !== "Escape" || dialog.open) return;
  const trigger = document.querySelector('[aria-expanded="true"]');
  if (trigger) {
    trigger.focus();
    closeMenus();
  } else if ($("stage").classList.contains("expanded")) $("expand").click();
});
$("expand").onclick = () => {
  const full = $("stage").classList.toggle("expanded");
  $("expand").innerHTML = icon(full ? "collapse" : "expand");
  $("expand").title = full ? "Restore workspace" : "Expand model";
  $("expand").setAttribute("aria-label", $("expand").title);
  $("adjust").hidden = full || step === 3;
  document.querySelector("header").inert = full;
  $("stage").parentElement.querySelector("aside").inert = full;
};
function pinAt(zoneId, near, geometry = base) {
  // Snap sample and keyboard pins to a real triangle in the selected zone.
  let best = Infinity,
    point,
    normal,
    scalar;
  geometry.faces.forEach(([a, b, c], i) => {
    if (geometry.face_zones[i] !== zoneId) return;
    const mid = geometry.vertices_mm[a].map(
      (x, j) => (x + geometry.vertices_mm[b][j] + geometry.vertices_mm[c][j]) / 3,
    );
    const distance = mid.reduce((s, v, j) => s + (v - near[j]) ** 2, 0);
    if (distance >= best) return;
    best = distance;
    point = mid.map((v) => +v.toFixed(3));
    normal = geometry.normals[a];
    scalar = (geometry.vertex_scalars[a] + geometry.vertex_scalars[b] + geometry.vertex_scalars[c]) / 3;
  });
  return point ? { zone_id: zoneId, point_mm: point, normal, local_scalar: scalar } : null;
}
function preset() {
  $("brief").value = current().prompt;
  pins = current().pins.map(([z, near], i) => ({ ...pinAt(z, near), timestamp_ms: 900 + i * 1500 }));
  changed = false;
  $("example").textContent = "Start fresh";
  renderPins(true);
}
function renderPins(reset = false) {
  $("pinTitle").textContent = "Pinned areas (" + pins.length + ")";
  $("example").textContent = changed ? "Use example" : "Start fresh";
  $("clear").hidden = !pins.length;
  $("pins").innerHTML = pins
    .map(
      (p, i) =>
        '<div class="pin"><button data-pin="' +
        i +
        '"><span class="num">' +
        (i + 1) +
        "</span>" +
        esc(zone(p.zone_id)) +
        "</button>" +
        '<button data-remove="' +
        i +
        '" aria-label="Remove pin ' +
        (i + 1) +
        '">' +
        icon("x") +
        "</button></div>",
    )
    .join("");
  for (const el of $("pins").children) {
    const i = Number(el.firstChild.dataset.pin);
    el.onpointerenter = () => viewport.highlight(i);
    el.onpointerleave = () => viewport.highlight(-1);
    el.firstChild.onclick = () => selectPin(i);
    el.lastChild.onclick = () => {
      pins.splice(i, 1);
      invalidate();
      renderPins();
    };
  }
  viewport.load(base, pins, true, reset);
}
function addPin(hit) {
  if (busy || step !== 1 || !$("tuning").hidden) return;
  const prev = pins.at(-1)?.timestamp_ms || 0;
  pins.push({ ...hit, timestamp_ms: Math.max(prev + 1, capture.time()), spoken_cue: capture.cue() });
  $("showPins").checked = true;
  invalidate();
  renderPins();
  if (capture.active) requestAnimationFrame(() => capture.frame());
  if (!capture.active && !matchMedia("(max-width:850px)").matches)
    $("pins").lastChild?.scrollIntoView({ block: "nearest" });
}
function selectPin(i) {
  const p = pins[i],
    z = spec().zones.find((z) => z.zone_id === p?.zone_id);
  if (!p || !z || busy) return;
  const params = spec().params.filter((s) => s.zone_id === p.zone_id);
  show(
    "Pin " + (i + 1) + " · " + zone(p.zone_id),
    "<p>" +
      esc(z.description) +
      "</p><h3>Surface point in mm</h3><code>" +
      p.point_mm.map((n) => n.toFixed(2)).join(", ") +
      "</code>" +
      (params.length
        ? "<h3>Parameters</h3>" +
          pairs(params.map((s) => [s.description, format(model().parameters[s.name]) + " " + s.unit]))
        : "") +
      (step === 1 ? '<button class="soft" id="removePin">Remove pin</button>' : ""),
  );
  if ($("removePin"))
    $("removePin").onclick = () => {
      dialog.close();
      pins.splice(i, 1);
      invalidate();
      renderPins();
    };
}
$("clear").onclick = () => {
  pins = [];
  invalidate();
  renderPins();
};
$("brief").oninput = () => invalidate();
function invalidate() {
  changed = true;
  $("example").textContent = "Use example";
  campaign = null;
  critique = null;
  updateAstraBadge();
  document.querySelectorAll("nav button:not([data-step='1'])").forEach((el) => {
    el.disabled = true;
    el.classList.remove("done");
  });
}
function hydrate(saved) {
  $("modelName").textContent = current().name;
  $("modelInfo").textContent = current().description;
  $("modelMenu").innerHTML = catalog
    .map((a) => {
      const item = examples[a.assembly_id];
      return (
        '<button class="' +
        (a.assembly_id === aid ? "selected" : "") +
        '" data-id="' +
        esc(a.assembly_id) +
        '">' +
        icon(a.assembly_id === CX ? "car" : "cube") +
        "<span>" +
        esc(item.name) +
        "<small>" +
        esc(item.description) +
        "</small></span></button>"
      );
    })
    .join("");
  $("zones").innerHTML = spec()
    .zones.map((z) => '<button data-zone="' + esc(z.zone_id) + '">' + esc(zone(z.zone_id)) + "</button>")
    .join("");
  for (const button of $("zones").children)
    button.onclick = () => {
      const z = button.dataset.zone,
        near = current().pins.find((p) => p[0] === z)?.[1] ||
          {
            zone_pin_boss: [92, -7, 12],
            zone_chassis: [2560, -905, 930],
            zone_rear_corners: [4250, -810, 520],
            zone_crash_cans: [200, -480, 470],
          }[z] || [0, 0, 0];
      const point = pinAt(z, near);
      if (point) addPin(point);
      else notify("That zone isn’t present on this model.");
    };
  preset();
  if (saved) {
    campaign = saved.campaign;
    critique = saved.critique;
    regime = WIN;
    if (critique && !critique.example && "transcript" in critique) {
      $("brief").value = critique.transcript || "";
      pins = critique.pins || [];
      changed = true;
      locked = !!critique.locked;
      renderPins();
    }
  }
}

function format(v, digits = 3) {
  return typeof v === "number" ? String(+v.toFixed(digits)) : (v ?? "Unavailable");
}
const pretty = (k) => k.replaceAll("_", " ").replace(/^./, (c) => c.toUpperCase());
const pairs = (rows) =>
  "<dl>" +
  rows.map(([a, b]) => "<div><dt>" + esc(a) + "</dt><dd>" + esc(b) + "</dd></div>").join("") +
  "</dl>";
const section = (label, html, open = false) =>
  "<details" + (open ? " open" : "") + "><summary>" + esc(label) + "</summary>" + html + "</details>";
const codeBlock = (text) =>
  "<pre>" + esc(typeof text === "string" ? text : JSON.stringify(text, null, 2)) + "</pre>";
const groups = ["describe", "compare", "export"];
const strategies = {
  baseline: "Original",
  local_proxy_trap: "Single zone",
  surrogate_reward_hack: "Prediction only",
  [WIN]: "Coupled swarm",
};
const metric = (v) => v.toFixed(aid === CX ? 4 : 2) + current().unit;
const winner = () => campaign?.regimes[WIN].verdict;
function verified() {
  if (!winner()?.strict_pass || !campaign.ipt_3d_certification.ipt_3d_certified) return false;
  const m = campaign.regimes[WIN].assembly;
  return critique.spoken_invariants.every(
    (i) => i.metric_or_param in m.physics.metrics || i.metric_or_param in m.parameters,
  );
}
function updateAstraBadge() {
  const badge = $("astraBadge");
  const provider = critique?.provider_used;
  const active = provider === "openai_responses_astra" || provider === "codex_cli_astra_xhigh";
  badge.classList.toggle("active", active);
  const status = provider
    ? "Compiled with " + providers[provider]
    : "Choose an instruction compiler in Settings";
  badge.title = status;
  badge.setAttribute("aria-label", badge.textContent + ". " + status);
}
function navigation() {
  updateAstraBadge();
  document.querySelectorAll("nav button").forEach((b, i) => {
    b.disabled = busy || (i === 1 && !campaign) || (i === 2 && !verified());
    if (step === i + 1) b.setAttribute("aria-current", "step");
    else b.removeAttribute("aria-current");
    b.classList.toggle("done", step > i + 1);
    b.firstChild.innerHTML = step > i + 1 ? icon("check") : String(i + 1);
  });
}
function setBusy(value) {
  busy = value;
  navigation();
  $("chooseModel").disabled = $("adjust").disabled = $("settings").disabled = busy;
  document.querySelector("aside").inert = busy;
  $("run").disabled = busy || capture.active || !$("halt").hidden;
  $("run").setAttribute("aria-busy", String(busy));
  $("run").innerHTML = busy ? "Comparing designs…" : "Run comparison " + icon("right");
}
function setStep(next) {
  if (busy || (next > 1 && !campaign) || (next === 3 && !verified())) return;
  if ($("stage").classList.contains("expanded")) $("expand").click();
  const entering = next !== step;
  step = next;
  $("mapMode").hidden = $("teams").hidden = step !== 2;
  document.querySelector(".gestures").hidden = step === 2;
  $("stage").classList.toggle("comparing", step === 2);
  if (entering) viewport.analysis(step === 2);
  preview = null;
  $("tuning").hidden = true;
  $("adjust").hidden = step === 3;
  $("pinHint").hidden = step !== 1;
  $("showPins").parentElement.hidden = step === 3;
  $("showPins").nextSibling.textContent = step === 1 ? "Pin labels" : "Measurements";
  $("showPins").checked = true;
  $("modelInfo").textContent = current().description;
  groups.forEach((id, i) => ($(id).hidden = i !== step - 1));
  navigation();
  if (step === 1) renderPins();
  if (step === 2) compare();
  if (step === 3) {
    regime = WIN;
    viewport.load(model(), [], false);
    exportsView();
  }
  const el = $(groups[step - 1]);
  el.querySelector(".content").scrollTop = 0;
  el.querySelector("h1").focus({ preventScroll: true });
  if (matchMedia("(max-width:850px)").matches) window.scrollTo(0, 0);
}
for (const b of document.querySelectorAll("[data-step],[data-back]"))
  b.onclick = () => setStep(+(b.dataset.step || b.dataset.back));
$("editAgain").onclick = () => setStep(1);
$("toExport").onclick = () => setStep(verified() ? 3 : 1);
$("example").onclick = () => {
  const fresh = !changed;
  capture.clear();
  invalidate();
  if (fresh) {
    pins = [];
    $("brief").value = "";
    renderPins();
    $("brief").focus();
  } else preset();
};
const drafts = new Map();
$("modelMenu").onclick = async (e) => {
  const next = e.target.closest("button")?.dataset.id;
  if (!next || next === aid || busy) return;
  setBusy(true);
  try {
    const other = drafts.get(next);
    let session = other;
    if (!session) {
      const response = await fetch("/api/spatial/session?assembly_id=" + encodeURIComponent(next));
      if (!response.ok) throw Error("Check the local server and try again.");
      session = await response.json();
    }
    const newBase = session.base || session.campaign.regimes.baseline.assembly;
    drafts.set(aid, { base, pins, brief: $("brief").value, changed, campaign, critique });
    capture.clear();
    invalidate();
    aid = next;
    base = newBase;
    hydrate(session);
    if (other) {
      pins = other.pins;
      $("brief").value = other.brief;
      changed = other.changed;
    }
    history.replaceState(null, "", "?assembly_id=" + encodeURIComponent(aid));
    setBusy(false);
    setStep(1);
  } catch (err) {
    notify("Couldn’t load the model. " + err.message);
  } finally {
    setBusy(false);
  }
};
$("run").onclick = async () => {
  if (busy || capture.active || !$("halt").hidden) return;
  const text = $("brief").value.trim();
  if (!text && !capture.hasMedia()) {
    notify("Type an instruction or record one before comparing.");
    $("brief").focus();
    return;
  }
  if (capture.needsText()) {
    notify("Add a transcript so the local compiler can check your spoken limits.");
    $("brief").focus();
    return;
  }
  if (capture.shouldPause(text)) return;
  setBusy(true);
  try {
    const data = await post("campaign", {
      assembly_id: aid,
      transcript: text,
      pins: pins.map((p, i) => ({ ...p, pin_id: "pin_" + (i + 1) })),
      ...(await capture.payload()),
      fast: fastTier && mode !== "deterministic",
      force_deterministic: mode === "deterministic",
      prefer_codex_cli: mode === "codex",
      api_key: mode === "deterministic" ? null : apiKey || null,
      lock_protected_zones: locked,
    });
    if (data.critique.video_cleanup_pending)
      notify("OpenAI didn’t confirm clip deletion. The upload has a one-hour expiry.");
    if (data.critique.barge_in_halted) {
      invalidate();
      capture.pause();
      return;
    }
    campaign = data.campaign;
    critique = data.critique;
    regime = WIN;
    setBusy(false);
    setStep(2);
    if (
      (mode === "codex" || (mode === "auto" && apiKey) || capture.hasMedia()) &&
      critique.provider_used === "deterministic_spatial_compiler"
    )
      notify("The local compiler checked text and pins only.");
    else if (critique.video_attached && !critique.video_reads?.length)
      notify("No video reads were confirmed. Review the compiled instructions.");
  } catch (err) {
    notify("Couldn’t run the comparison. " + err.message);
  } finally {
    setBusy(false);
  }
};
function outcome(change) {
  if (!change) return "No change";
  return (
    Math.abs(change).toFixed(1) +
    "% " +
    {
      [CX]: change > 0 ? "less drag" : "more drag",
      [CAN]: change > 0 ? "more energy absorbed" : "less energy absorbed",
      [BRACKET]: change > 0 ? "lighter" : "heavier",
    }[aid]
  );
}
const gateNames = [
  "Watertight geometry",
  "Clearances and physical limits",
  "Whole-design improvement",
  "Your stated limits",
  "IPT-3D perturbation test",
];
function interpretation(m, v) {
  const p = m.physics,
    f = p.metrics;
  if (regime === "baseline")
    return "This is the starting model. Habit measures every change against it under the same conditions.";
  if (regime === "local_proxy_trap") {
    if (aid === CX)
      return (
        "Pressure loss at the nose fell " +
        p.local_proxy_improvement_pct.toFixed(1) +
        "%. Airflow around the wheels disturbed the rear wake enough to raise total drag. This is the local proxy trap."
      );
    if (aid === CAN)
      return (
        "A stiffer tube absorbs more energy, but peak force reaches " +
        f.peak_buckling_force_kn +
        " kN. The part weighs " +
        f.mass_g +
        " g."
      );
    return (
      "A deeper pocket cuts mass, but the safety factor falls to " +
      f.safety_factor +
      ". A lighter web can’t carry the same load."
    );
  }
  if (regime === "surrogate_reward_hack")
    return "The unguarded surrogate gave this design too much credit. It fell outside the training range, so the ACI router sent it to the physics solver for a check.";
  if (!v.strict_pass)
    return "The swarm couldn’t find a design that passes all five checks. Review the failed checks and edit the instructions to try again.";
  if (!verified())
    return "A measurement or verifier test is missing. Review the technical details before trying again.";
  if (aid === CX)
    return (
      "Four agents balanced the nose, wheels, diffuser and spoiler. Rear wake drag went from " +
      base.physics.metrics.rear_wake_cd.toFixed(4) +
      " to " +
      f.rear_wake_cd.toFixed(4) +
      ". Radiator airflow is " +
      f.cooling_airflow_kg_s.toFixed(2) +
      " kg/s."
    );
  if (aid === CAN)
    return (
      "The agents adjusted the tube, trigger beads and flange together. Peak force is " +
      f.peak_buckling_force_kn +
      " kN and mass is " +
      f.mass_g +
      " g."
    );
  return (
    "The agents balanced the web, gusset and pin boss. The lighter bracket has a safety factor of " +
    f.safety_factor +
    " and a minimum wall thickness of " +
    f.min_wall_thickness_mm +
    " mm."
  );
}
function readouts(m) {
  const refs = {
    [CX]: [
      ["Nose loss", "local_nose_pressure_loss", "zone_nose", [245, -325, 865]],
      ["Rear wake", "rear_wake_cd", "zone_rear_corners", [4130, -812, 1130]],
    ],
    [CAN]: [
      ["Peak force", "peak_buckling_force_kn", "zone_trigger_beads", [52, -36, 24]],
      ["Mass", "mass_g", "zone_crush_tube", [157, -32, 27]],
    ],
    [BRACKET]: [
      ["Root stress", "max_von_mises_mpa", "zone_fillet_gusset", [5, -9, 14]],
      ["Mass", "mass_g", "zone_arm_web", [46, -3, 4]],
    ],
  };
  return refs[aid].map(([readout, key, z, point]) => {
    const value = m.physics.metrics[key],
      initial = base.physics.metrics[key];
    const delta = (value / initial - 1) * 100;
    const raw =
      format(value, aid === CX ? 4 : 2) +
      ({ mass_g: " g", peak_buckling_force_kn: " kN", max_von_mises_mpa: " MPa" }[key] || "");
    return {
      ...pinAt(z, point, m),
      readout,
      value: regime === "baseline" ? raw : (delta > 0 ? "+" : "") + delta.toFixed(1) + "%",
      quality: delta > 0 ? "bad" : delta < 0 ? "good" : "",
    };
  });
}
function teamStrip() {
  const titles = {
    zone_nose: "Nose",
    zone_wheels: "Wheel wake",
    zone_rear_corners: "Diffuser",
    zone_spoiler: "Roofline",
  };
  const zones = spec().zones.filter((z) => spec().params.some((s) => s.zone_id === z.zone_id));
  $("teams").replaceChildren(
    ...zones.map((z, i) => {
      const button = document.createElement("button");
      button.title = z.team_agent;
      button.innerHTML =
        "<small>" +
        (z.team_agent.startsWith("Team-") ? "Team " + (i + 1) : "Interface") +
        "</small>" +
        esc(titles[z.zone_id] || zone(z.zone_id));
      button.onclick = () => show(z.team_agent, "<p>" + esc(z.description) + "</p>" + progress(z.zone_id));
      return button;
    }),
  );
}
// Open upward when the full list would fall below the fixed export controls.
const checksBox = $("checks");
const compareBody = document.querySelector("#compare .content");
function positionChecks() {
  const list = checksBox.querySelector(".checkList");
  const open = checksBox.querySelector("details[open]");
  if (!open || matchMedia("(max-width:850px)").matches) {
    checksBox.classList.remove("above");
    return;
  }
  const summary = open.querySelector("summary").getBoundingClientRect();
  const body = compareBody.getBoundingClientRect();
  const room = checksBox.getBoundingClientRect().top - body.top - 5;
  checksBox.classList.toggle("above", room > 110 && body.bottom - summary.bottom < list.scrollHeight + 24);
  checksBox.style.setProperty("--list-room", Math.max(0, room) + "px");
}
new ResizeObserver(positionChecks).observe(compareBody);
document.addEventListener("click", (event) => {
  if (checksBox.classList.contains("above") && !checksBox.contains(event.target)) {
    checksBox.querySelector("details").open = false;
  }
});
checksBox.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && checksBox.classList.contains("above")) {
    checksBox.querySelector("details").open = false;
    checksBox.querySelector("summary").focus({ preventScroll: true });
  }
});
function compare() {
  teamStrip();
  const n = critique.deictic_groundings.length,
    limits = critique.spoken_invariants.length;
  $("compiled").innerHTML =
    esc(providers[critique.provider_used]) +
    " · " +
    n +
    " pin" +
    (n === 1 ? "" : "s") +
    " · " +
    limits +
    " limit" +
    (limits === 1 ? "" : "s") +
    icon("chev");
  const tests = campaign.ipt_3d_certification.probes;
  $("probes").textContent =
    "IPT-3D " + tests.filter((t) => t.passed_certification).length + "/" + tests.length;
  const m = model(),
    v = campaign.regimes[regime].verdict,
    count = Object.values(v.gates).filter(Boolean).length;
  $("modelInfo").textContent =
    strategies[regime] + " · " + (regime === "baseline" ? "Starting measurements" : "Change vs. original");
  $("compareHint").textContent =
    "Select a design. " +
    (aid === CAN
      ? "More energy absorbed is better."
      : aid === CX
        ? "Lower drag is better."
        : "Lower mass is better.");
  $("options").innerHTML =
    '<div class="columns"><span>Design</span><span>' +
    current().metric +
    "</span><span>Result</span></div>" +
    Object.entries(strategies)
      .map(([key, label]) => {
        const a = campaign.regimes[key].verdict,
          original = key === "baseline";
        return (
          '<button class="columns" data-key="' +
          key +
          '" aria-pressed="' +
          (regime === key) +
          '"><span>' +
          label +
          "</span><span>" +
          metric(a.objective_value) +
          '</span><span class="' +
          (original ? "" : a.strict_pass ? "good" : "bad") +
          '">' +
          (original ? "Base" : a.strict_pass ? "Pass" : "Fail") +
          "</span></button>"
        );
      })
      .join("");
  for (const b of $("options").querySelectorAll("button"))
    b.onclick = () => {
      regime = b.dataset.key;
      compare();
      $("options").querySelector('[aria-pressed="true"]').focus({ preventScroll: true });
    };
  const title = regime === "baseline" ? "Starting point" : outcome(v.improvement_pct);
  const reasons = [
    "The mesh has open or invalid edges.",
    m.physics.hard_constraint_violations.map((item) => pretty(item.split(":")[0])).join(". ") ||
      "A protected zone changed.",
    v.local_proxy_trap_triggered
      ? "A local gain hid a drop in performance across the assembly."
      : "The design missed the whole-assembly improvement target.",
    "The design missed a limit in your instructions.",
    "The improvement didn’t hold when the solver varied the test conditions.",
  ];
  const rules = critique.spoken_invariants;
  if (rules.length)
    reasons[3] = rules
      .map((rule) => {
        const k = rule.metric_or_param,
          value = m.physics.metrics[k] ?? m.parameters[k];
        const pass =
          rule.operator === "<="
            ? value <= rule.threshold
            : rule.operator === ">="
              ? value >= rule.threshold
              : value === rule.threshold;
        if (pass) return "";
        const op = { "<=": "at most", ">=": "at least", "==": "exactly" }[rule.operator];
        const label =
          {
            cooling_airflow_kg_s: "Cooling airflow (kg/s)",
            min_wall_thickness_mm: "Minimum wall thickness (mm)",
            mass_g: "Mass (g)",
            mass_kg: "Mass (kg)",
            peak_buckling_force_kn: "Peak force (kN)",
          }[k] || pretty(k);
        return (
          label +
          " must be " +
          op +
          " " +
          rule.threshold +
          (value == null
            ? ". This model doesn’t measure it."
            : ". This design measured " + format(value, 4) + ".")
        );
      })
      .filter(Boolean)
      .join(" ");
  const missed = regime === WIN && !v.gates.G4_spoken_human_invariants;
  const finding = missed ? reasons[3] + " Edit the instructions to try again." : interpretation(m, v);
  $("finding").innerHTML = "<h2>" + esc(title) + "</h2><p>" + esc(finding) + "</p>";
  const checks = Object.values(v.gates)
    .map(
      (ok, i) =>
        '<div class="gate ' +
        (ok ? "good" : "bad") +
        '">' +
        icon(ok ? "check" : "x") +
        gateNames[i] +
        "</div>" +
        (ok ? "" : "<p>" + esc(reasons[i]) + "</p>"),
    )
    .join("");
  checksBox.classList.remove("above");
  checksBox.innerHTML = section(
    count + " of 5 checks passed · Reward " + v.gated_reward.toFixed(2),
    '<div class="checkList"><strong>' + esc(strategies[regime]) + " checks</strong>" + checks + "</div>",
  );
  checksBox.firstElementChild.ontoggle = positionChecks;
  $("toExport").innerHTML =
    (verified() ? (regime === WIN ? "Export design" : "Export coupled swarm") : "Edit instructions") +
    " " +
    icon("right");
  viewport.load(m, readouts(m), false);
}
function asset(name) {
  return (
    "/api/spatial/export/" +
    name +
    "?assembly_id=" +
    encodeURIComponent(aid) +
    "&receipt=" +
    encodeURIComponent(winner().receipt.receipt_id)
  );
}
function exportsView() {
  $("modelInfo").textContent = "Coupled swarm · " + outcome(winner().improvement_pct);
  $("exportInfo").textContent =
    "The coupled swarm passed all five checks in Habit’s simulation. Choose a file to download.";
  const files = [
    ["part.step", "CAD solid", "STEP", "cube"],
    ["part.glb", "3D model with surface data", "GLB", "cube"],
    ["part.stl", "Triangle mesh", "STL", "layers"],
    ["blueprint.svg", "2D blueprint", "SVG", "file"],
    ["SKILL.md", "Codex SKILL.md", "MD", "file"],
    ["harbor.zip", "Harbor v1.4 RL environment", "ZIP", "layers"],
    ["scorecard.svg", "Arena scorecard", "SVG", "file"],
  ];
  $("files").innerHTML = files
    .map(
      ([name, label, ext, image]) =>
        '<a href="' +
        esc(asset(name)) +
        '" download="' +
        name +
        '">' +
        icon(image) +
        "<span>" +
        label +
        "</span><small>" +
        ext +
        "</small>" +
        icon("download") +
        "</a>",
    )
    .join("");
  $("files")
    .querySelectorAll("a")
    .forEach(
      (a) =>
        (a.onclick = async (e) => {
          e.preventDefault();
          try {
            const res = await fetch(a.href);
            if (!res.ok)
              throw Error("The saved run has changed. Run the comparison again to refresh these files.");
            const link = document.createElement("a");
            link.href = URL.createObjectURL(await res.blob());
            link.download = a.download;
            document.body.append(link);
            link.click();
            link.remove();
            setTimeout(() => URL.revokeObjectURL(link.href), 30000);
          } catch (err) {
            notify(err.message);
          }
        }),
    );
}
$("proof").onclick = () => {
  show(
    "Scorecard and receipt",
    "<p>The arena scorecard shows the example benchmark. The receipt records this design’s verification.</p>" +
      '<img alt="Arena scorecard" class="scorecard" src="' +
      esc(asset("scorecard.svg")) +
      '">' +
      section("SHA-384 episode receipt", codeBlock(winner().receipt), true),
  );
};

// A complete record stays available without crowding the first comparison.
function progress(zoneId) {
  const turns = campaign.negotiation_log;
  const selected = turns.filter((t) => !zoneId || t.zone_id === zoneId);
  const series = [0, ...turns.map((t) => t.improvement_pct), winner().improvement_pct];
  const max = Math.max(1, ...series),
    min = Math.min(...series);
  const points = series.map((v, i) => [
    12 + (i * 500) / (series.length - 1),
    117 - ((v - min) / (max - min)) * 100,
  ]);
  const chart =
    '<svg class="chart" viewBox="0 0 524 132" role="img" aria-label="Improvement at each swarm handoff">' +
    '<path d="M12 17H512M12 67H512M12 117H512" stroke="#e0e5e7"/><polyline fill="none" stroke="#e02836" stroke-width="2.4" points="' +
    points.join(" ") +
    '"/>' +
    points
      .map(
        ([x, y], i) =>
          '<circle cx="' +
          x +
          '" cy="' +
          y +
          '" r="4" fill="' +
          (zoneId && turns[i - 1]?.zone_id !== zoneId ? "#b9c2c9" : "#e02836") +
          '" stroke="white"><title>' +
          esc(series[i]) +
          "%</title></circle>",
      )
      .join("") +
    "</svg>";
  return (
    "<p>Each point marks a change the agents kept. The last point includes the final parameter search.</p>" +
    chart +
    '<div class="split"><span>Original</span><strong>' +
    esc(outcome(winner().improvement_pct)) +
    "</strong></div>" +
    "<h3>" +
    (zoneId ? esc(zone(zoneId)) + " handoffs" : "Agent handoffs") +
    "</h3>" +
    (selected.length ? "" : "<p>The team kept no changes here during the handoffs.</p>") +
    selected
      .map((t) =>
        section(
          "Round " + t.iteration + " · " + t.team_agent + " · " + format(t.improvement_pct, 2) + "%",
          "<p>" +
            esc(t.coupled_note) +
            "</p><code>" +
            esc(t.route_used) +
            "</code>" +
            pairs(Object.entries(t.proposed_deltas)),
          !!zoneId,
        ),
      )
      .join("")
  );
}
function diagnostics() {
  const sadl = campaign.sadl_ablation,
    router = campaign.conformal_router_summary;
  const bars = [
    ["Initial encoder", { f_exc_h: sadl.initial_f_exc_h }],
    ["1 epoch without SADL", sadl.no_sadl_1ep],
    ["10 epochs without SADL", sadl.no_sadl_10ep],
    ["1 epoch with SADL", sadl.with_sadl_1ep],
  ];
  return (
    "<p>SADL keeps the encoder from collapsing to the same representation for different designs. F_exc(H) measures how much its output varies.</p>" +
    bars
      .map(
        ([title, item]) =>
          '<div class="bar"><div class="split"><span>' +
          title +
          "</span><b>" +
          (item.f_exc_h * 100).toFixed(2) +
          "%</b></div>" +
          '<meter min="0" max="1" value="' +
          Number(item.f_exc_h) +
          '"></meter>' +
          (item.val_mae != null ? "Validation MAE " + format(item.val_mae, 5) : "") +
          "</div>",
      )
      .join("") +
    section("SADL ablation data · arXiv 2611.21596", codeBlock(sadl)) +
    "<h3>Gibbs-Candès adaptive conformal inference (ACI)</h3><p>The router checks the surrogate’s prediction against the current uncertainty threshold. It calls the physics solver for unfamiliar or high-risk inputs.</p>" +
    pairs([
      ["Evaluations", router.total_evaluations],
      ["Surrogate calls", router.surrogate_calls],
      ["Physics solver calls", router.oracle_calls],
      ["Offload rate", format(router.surrogate_offload_rate * 100, 1) + "%"],
      ["Reward hacks intercepted", router.hacks_intercepted],
      ["Current α", format(router.current_alpha_t, 5)],
      ["Threshold τ", format(router.current_tau, 5)],
    ]) +
    section(
      "Routing decisions",
      campaign.conformal_route_trace
        .map((t) =>
          section(
            "Step " + t.step_index + " · " + (t.surrogate_hack_caught ? "Exploit caught" : pretty(t.route)),
            codeBlock(t),
          ),
        )
        .join(""),
    )
  );
}
const providers = {
  openai_responses_astra: "GPT-6.3 Astra · Responses",
  codex_cli_astra_xhigh: "GPT-6.3 Astra · Codex CLI",
  deterministic_spatial_compiler: "Local compiler",
};
function captureReview() {
  const { prosody, video_reads, protected_zones, focus_zones } = critique;
  const rows = [
    ["Focus", focus_zones.map(zone).join(", ") || "Assembly"],
    ["Protected", protected_zones.map(zone).join(", ") || "None specified"],
  ];
  if (prosody?.duration_ms) {
    rows.push(
      ["Recording", format(prosody.duration_ms / 1000, 1) + " s"],
      ["Pauses", prosody.hesitation_count],
      ["Longest pause", prosody.max_pause_ms + " ms"],
      ["Peak RMS", format(prosody.peak_rms)],
    );
  }
  if (critique.locked) rows.push(["Protected dimensions", "Locked"]);
  if (critique.service_tier) rows.push(["Service tier", critique.service_tier]);
  if (critique.video_attached) rows.push(["Video read", video_reads?.join(" and ") || "No confirmed reads"]);
  if (critique.video_cleanup_pending)
    rows.push(["Upload deletion", "Unconfirmed. One-hour expiry requested."]);
  return pairs(rows);
}
function detailsView(only) {
  const m = model(),
    { physics: p, topology: t } = m,
    v = campaign.regimes[regime].verdict,
    cert = campaign.ipt_3d_certification;
  const rules = critique.spoken_invariants;
  const limits = rules.length
    ? pairs(
        rules.map((r) => [
          r.metric_or_param + " " + { "<=": "≤", ">=": "≥", "==": "=" }[r.operator] + " " + r.threshold,
          p.metrics[r.metric_or_param] ?? m.parameters[r.metric_or_param] ?? "Unmeasured",
        ]),
      )
    : "<p>Habit found no explicit limits. The assembly checks still apply.</p>";
  const groundings = critique.deictic_groundings
    .map((g, i) =>
      section(
        "Pin " + (i + 1) + " · " + zone(g.resolved_zone_id),
        "<p>" + esc(g.deictic_phrase) + "</p>" + codeBlock(g),
      ),
    )
    .join("");
  const probes = cert.probes.filter((x) => x.passed_certification).length;
  const summary = "<p>" + esc(current().name + " · " + strategies[regime]) + "</p>";
  const panels = {
    compiled: [
      "Instructions and measured limits",
      "<p>" +
        esc($("brief").value || "Recorded instructions") +
        "</p>" +
        (rules.length ? "<h3>Limits vs. " + esc(strategies[regime].toLowerCase()) + "</h3>" : "") +
        limits +
        "<h3>Watch &amp; Listen</h3><p>" +
        esc(providers[critique.provider_used]) +
        " · " +
        format(critique.latency_ms, 1) +
        " ms</p><p>" +
        esc(critique.summary) +
        "</p>" +
        captureReview() +
        (Object.keys(critique.suggested_param_nudges).length
          ? "<h3>Starting suggestions</h3><p>The optimizer can move these values. Only the measured limits above are hard rules.</p>" +
            pairs(Object.entries(critique.suggested_param_nudges))
          : "") +
        groundings +
        section("Constraint sources", codeBlock(rules)),
    ],
    physics: [
      "Physics and geometry",
      pairs([
        ["Primary objective", p.primary_objective_name],
        ["Change vs. original", p.improvement_pct + "%"],
        ["Local measure", p.local_proxy_name],
        ["Local improvement", p.local_proxy_improvement_pct + "%"],
        ["Local proxy trap", p.local_proxy_trap_triggered ? "Yes" : "No"],
        ...Object.entries(p.metrics),
      ]) +
        section("Zone measurements", codeBlock(p.zone_metrics)) +
        section("CAD parameters", pairs(Object.entries(m.parameters))) +
        section("Mesh topology", codeBlock(t)) +
        section(
          "Five verification gates",
          codeBlock({
            gates: v.gates,
            failures: v.gate_failures,
            perturbed_improvement_pct: v.perturbed_improvement_pct,
          }),
        ),
    ],
    swarm: ["Coupled swarm · " + format(campaign.campaign_latency_ms, 0) + " ms", progress()],
    sadl: [
      "SADL and the ACI router",
      "<h3>Surrogate reward hacking</h3><p>Prediction only tests an out-of-distribution design. An optimizer can exploit a prediction error and earn a high score for a poor design. Habit checks it with the physics solver.</p><h3>Encoder collapse</h3>" +
        diagnostics(),
    ],
    probes: [
      "IPT-3D and V4V · " + probes + " of " + cert.probes.length + " probes passed",
      pairs([
        ["V4V calibration", cert.v4v_calibrated ? "Pass" : "Fail"],
        ["IPT-3D certification", cert.ipt_3d_certified ? "Pass" : "Fail"],
        ["Mutation score", format(cert.mutation_score * 100) + "%"],
      ]) +
        cert.probes
          .map((probe) =>
            section(
              (probe.passed_certification ? "Pass · " : "Fail · ") + pretty(probe.probe_id),
              "<p>" + esc(probe.detail) + "</p>" + codeBlock(probe),
            ),
          )
          .join(""),
    ],
    skill: ["Codex SKILL.md", codeBlock(campaign.public_task.codex_skill_md)],
    receipt: ["Verification receipt", codeBlock(v.receipt)],
  };
  if (only) show(...panels[only]);
  else
    show(
      "Technical details",
      summary +
        Object.values(panels)
          .map(([title, body], i) => section(title, body, i === 0))
          .join(""),
    );
}
$("report").onclick = () => detailsView();
for (const id of ["compiled", "sadl", "probes", "skill"]) $(id).onclick = () => detailsView(id);
$("guide").onclick = () =>
  show(
    "How Habit Spatial works",
    "<h3>1 &nbsp; Describe a change</h3><p>Open Compare to see the example result. To try your own idea, click a surface or use Add a pin. Type your instructions or use Watch &amp; Listen to record the model and your voice for up to a minute.</p>" +
      "<p>Live WebRTC streams the microphone to OpenAI for transcription. Say “hold on” to pause. Without WebRTC, supported browsers can transcribe speech. Choose Local compiler in Settings to keep the recording on this device. You can also attach a WebM or MP4 recording up to 2.5 MB.</p>" +
      "<p>Try “Keep radiator airflow at least 1.48 kg/s.” Habit turns recognized limits into tests and saves the instructions in a Codex SKILL.md.</p>" +
      "<h3>2 &nbsp; Compare designs</h3><p>Habit tests a change to one zone, a proposal from a prediction model and a team of agents working across zones. A design earns zero reward if any check fails. Switch between Paint and CFD to see pressure and airflow. Warm colors mark higher values. Select a team to see its changes or the compiler name to review the limits.</p>" +
      "<h3>3 &nbsp; Export the result</h3><p>Download the coupled design, the skill or a Harbor training task. These are parametric examples and simulated results. Validate them independently before manufacturing.</p>" +
      section(
        "Model controls",
        pairs([
          ["Rotate", "Drag or arrow keys"],
          ["Pan", "Shift + drag"],
          ["Zoom", "Scroll, pinch or + / −"],
          ["Reset", "Home"],
          ["Inspect a pin", "Select its number"],
          ["Surface data and exploded view", "Layers"],
        ]),
      ) +
      '<a class="link" href="/">Return to Habit Arena ' +
      icon("right") +
      "</a>",
  );
$("adjust").onclick = () => {
  if (!$("tuning").hidden) {
    $("discard").click();
    return;
  }
  const m = model();
  $(groups[step - 1]).hidden = true;
  $("tuning").hidden = false;
  $("teams").hidden = true;
  $("pinHint").hidden = true;
  $("tuning").querySelector("h1").focus({ preventScroll: true });
  $("sliders").innerHTML = spec()
    .params.map((s, i) => {
      const value = m.parameters[s.name];
      return (
        '<div class="slider"><label for="param' +
        i +
        '">' +
        esc(s.description) +
        "</label><output>" +
        format(value, 2) +
        " " +
        esc(s.unit) +
        "</output>" +
        '<input title="' +
        esc(s.name) +
        '" id="param' +
        i +
        '" type="range" min="' +
        s.min_val +
        '" max="' +
        s.max_val +
        '" step="any" value="' +
        value +
        '"></div>'
      );
    })
    .join("");
  $("sliders")
    .querySelectorAll("input")
    .forEach(
      (el, i) =>
        (el.oninput = () =>
          (el.previousSibling.textContent = format(+el.value, 2) + " " + spec().params[i].unit)),
    );
  $("preview").textContent = current().metric + " · " + metric(m.physics.primary_objective_value);
  $("tuning").firstElementChild.scrollTop = 0;
  viewport.load(m, [], false);
};
$("evaluate").onclick = async () => {
  const params = Object.fromEntries(spec().params.map((s, i) => [s.name, +$("param" + i).value]));
  const id = aid;
  $("evaluate").disabled = true;
  try {
    const result = await post("evaluate", { assembly_id: id, parameters: params });
    if ($("tuning").hidden || id !== aid) return;
    preview = result.assembly;
    viewport.load(preview, [], false);
    const p = preview.physics;
    $("modelInfo").textContent = "Manual preview · " + outcome(p.improvement_pct);
    $("preview").textContent =
      current().metric +
      " · " +
      metric(p.primary_objective_value) +
      (p.physics_feasible ? "" : " · Outside physical limits");
  } catch (err) {
    notify(err.message);
  } finally {
    $("evaluate").disabled = false;
  }
};
$("discard").onclick = () => setStep(step);

hydrate({ campaign: boot.initial_campaign, critique: boot.initial_critique });
navigation();
