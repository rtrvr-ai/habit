// Keep keys and media in this page only. Starting a run is a separate action.
function stopTracks(stream) {
  stream?.getTracks().forEach((t) => t.stop());
}
function snapshot(source, width, height) {
  const c = document.createElement("canvas");
  c.width = width;
  c.height = height;
  const g = c.getContext("2d");
  g.fillStyle = "white";
  g.fillRect(0, 0, width, height);
  g.drawImage(source, 0, 0, width, height);
  return c.toDataURL("image/png");
}
async function audioWav(context, chunks) {
  const decoded = await context.decodeAudioData(await new Blob(chunks).arrayBuffer());
  const rate = 16000,
    length = Math.ceil(decoded.duration * rate);
  const offline = new OfflineAudioContext(1, length, rate);
  const source = offline.createBufferSource();
  source.buffer = decoded;
  source.connect(offline.destination);
  source.start();
  const raw = (await offline.startRendering()).getChannelData(0);
  const bytes = new ArrayBuffer(44 + length * 2),
    data = new DataView(bytes);
  const text = (offset, s) => [...s].forEach((c, i) => data.setUint8(offset + i, c.charCodeAt(0)));
  text(0, "RIFF");
  data.setUint32(4, 36 + length * 2, true);
  text(8, "WAVEfmt ");
  data.setUint32(16, 16, true);
  data.setUint16(20, 1, true);
  data.setUint16(22, 1, true);
  data.setUint32(24, rate, true);
  data.setUint32(28, rate * 2, true);
  data.setUint16(32, 2, true);
  data.setUint16(34, 16, true);
  text(36, "data");
  data.setUint32(40, length * 2, true);
  raw.forEach((x, i) => data.setInt16(44 + i * 2, Math.max(-1, Math.min(1, x)) * 32767, true));
  return encodeMedia(new Blob([bytes]));
}
function encodeMedia(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(",")[1]);
    reader.onerror = reject;
    reader.readAsDataURL(blob);
  });
}
const clipLimit = 2.5 * 1024 ** 2;
// The microphone clock is shared by the WAV fallback and the video track.
// Redraw static views as well, so long pauses are represented in the clip.
function recordViewport(mic) {
  const source = $("cadCanvas"),
    canvas = document.createElement("canvas");
  if (!canvas.captureStream) return;
  const mimeType = ["video/webm;codecs=vp8,opus", "video/mp4", "video/webm"].find((t) =>
    MediaRecorder.isTypeSupported(t),
  );
  if (!mimeType) return;
  const scale = Math.min(1, 720 / Math.max(source.width, source.height));
  canvas.width = 2 * Math.round((source.width * scale) / 2);
  canvas.height = 2 * Math.round((source.height * scale) / 2);
  const g = canvas.getContext("2d");
  const copy = () => {
    g.fillStyle = "white";
    g.fillRect(0, 0, canvas.width, canvas.height);
    const k = Math.min(canvas.width / source.width, canvas.height / source.height);
    const w = source.width * k,
      h = source.height * k;
    g.drawImage(source, (canvas.width - w) / 2, (canvas.height - h) / 2, w, h);
  };
  const video = canvas.captureStream(12);
  const chunks = [];
  try {
    const mux = new MediaStream([...video.getVideoTracks(), ...mic.getAudioTracks()]);
    const recorder = new MediaRecorder(mux, {
      mimeType,
      videoBitsPerSecond: 235000,
      audioBitsPerSecond: 40000,
    });
    const done = new Promise((resolve) => {
      recorder.ondataavailable = (e) => {
        if (e.data.size) chunks.push(e.data);
      };
      recorder.onerror = () => resolve(null);
      recorder.onstop = () => {
        const blob = new Blob(chunks, { type: mimeType.split(";")[0] });
        resolve(blob.size && blob.size <= clipLimit ? blob : null);
      };
    });
    recorder.start(1000);
    copy();
    const timer = setInterval(copy, 90);
    return () => {
      clearInterval(timer);
      if (recorder.state !== "inactive") recorder.stop();
      stopTracks(video);
      return done;
    };
  } catch {
    stopTracks(video);
  }
}
const capture = (() => {
  let stream,
    camera,
    recorder,
    speech,
    audioContext,
    startTime,
    prosody = {},
    timer,
    live = false;
  let clip = null,
    finishClip,
    recordedClip,
    peer,
    finishSpeech;
  let audio = null,
    photo = null,
    views = [],
    spoken = "",
    before = "";
  const brake = /\b(hold\W+on|wait\W+stop|freeze\W+run|abort\W+that|emergency\W+stop)\b/i;
  function note(s) {
    $("captureNote").textContent = s;
    $("captureNote").hidden = !s;
  }
  function frame() {
    const c = $("cadCanvas");
    if (!c.width) return;
    const scale = Math.min(1, 540 / Math.max(c.width, c.height));
    views.push(snapshot(c, Math.round(c.width * scale), Math.round(c.height * scale)));
    if (views.length > 2) views.splice(1, 1);
  }
  function attachments() {
    $("attachments").innerHTML =
      (clip
        ? '<div class="row"><button id="playClip" title="Preview recording">' +
          icon("film") +
          (audio ? Math.ceil(prosody.duration_ms / 1000) + "s orbit + voice" : "CAD recording") +
          '</button><button id="dropClip" aria-label="Remove recording">' +
          icon("x") +
          "</button></div>"
        : audio
          ? '<button id="dropAudio" title="Remove audio">' +
            icon("wave") +
            Math.ceil(prosody.duration_ms / 1000) +
            "s " +
            icon("x") +
            "</button>"
          : "") +
      (photo
        ? '<button id="dropPhoto" title="Remove photo"><img alt="Part photo" src="' +
          photo +
          '">' +
          icon("x") +
          "</button>"
        : "");
    if ($("playClip"))
      $("playClip").onclick = () => {
        const url = URL.createObjectURL(clip);
        show("Recording", '<video controls playsinline id="previewClip"></video>');
        $("previewClip").src = url;
        dialog.addEventListener("close", () => URL.revokeObjectURL(url), { once: true });
      };
    const remove = $("dropClip") || $("dropAudio");
    if (remove)
      remove.onclick = () => {
        audio = clip = null;
        views = [];
        prosody = {};
        invalidate();
        attachments();
      };
    if ($("dropPhoto"))
      $("dropPhoto").onclick = () => {
        photo = null;
        invalidate();
        attachments();
      };
    note(
      clip || audio || photo
        ? mode === "deterministic"
          ? "Only text and pins are used locally. Add any spoken limits to the instructions."
          : "Run comparison sends the attachments to Astra if a key is available. Check the text before running."
        : $("rtc").checked
          ? "Watch & Listen will stream your microphone to OpenAI. Say “hold on” to pause."
          : "",
    );
  }
  $("rtc").onchange = () => {
    if ($("rtc").checked)
      note("Watch & Listen will stream your microphone to OpenAI. Say “hold on” to pause.");
    else attachments();
  };
  $("upload").onclick = () => $("clip").click();
  $("clip").onchange = async (e) => {
    const file = e.target.files[0];
    e.target.value = "";
    if (!file) return;
    if (!["video/webm", "video/mp4"].includes(file.type) || !file.size || file.size > clipLimit) {
      note("Choose a WebM or MP4 CAD recording up to 2.5 MB.");
      return;
    }
    const bytes = await file
      .slice(0, 12)
      .arrayBuffer()
      .catch(() => null);
    const header = new Uint8Array(bytes);
    const signature =
      file.type === "video/webm"
        ? header.slice(0, 4).join() === "26,69,223,163"
        : String.fromCharCode(...header.slice(4, 8)) === "ftyp";
    if (!signature) {
      note("This clip doesn’t match its video format.");
      return;
    }
    if (live || busy || step !== 1) return;
    if (!changed) {
      $("brief").value = "";
      pins = [];
      renderPins();
    }
    clip = file;
    audio = null;
    views = [];
    prosody = {};
    invalidate();
    attachments();
  };
  function clear() {
    clip = null;
    audio = null;
    photo = null;
    views = [];
    spoken = "";
    prosody = {};
    $("halt").hidden = true;
    attachments();
    $("run").disabled = busy;
  }
  function state(active) {
    $("mic").classList.toggle("listening", active);
    $("mic").innerHTML = active ? icon("stop") + "Stop" : icon("wave") + "Watch &amp; Listen";
    $("wave").hidden = !active;
    for (const id of [
      "example",
      "chooseModel",
      "camera",
      "upload",
      "adjust",
      "settings",
      "engine",
      "rtc",
      "expand",
    ])
      $(id).disabled = active;
    document.querySelector("nav").inert = active;
    $("attachments").inert = active;
    $("brief").readOnly = active;
    $("resume").disabled = active;
    $("run").disabled = active || !$("halt").hidden;
  }
  function pause() {
    $("halt").hidden = false;
    $("run").disabled = true;
    if (live) stop();
    $("halt").scrollIntoView({ block: "nearest" });
  }
  $("resume").onclick = () => {
    const removeBrake = (text) =>
      text
        .replace(new RegExp(brake.source + "[,!.?]*", "gi"), "")
        .replace(/^[.,!\s]+/, "")
        .trim();
    $("brief").value = removeBrake($("brief").value);
    pins.forEach((p) => {
      if (p.spoken_cue) p.spoken_cue = removeBrake(p.spoken_cue);
    });
    if (audio || clip) {
      audio = clip = recordedClip = null;
      views = [];
      prosody = {};
      attachments();
    }
    prosody.barge_in_detected = false;
    prosody.barge_in_phrase = "";
    $("halt").hidden = true;
    $("run").disabled = live;
    invalidate();
  };
  function updateSpeech(text) {
    spoken = text.trim();
    $("brief").value = [before, spoken].filter(Boolean).join(" ");
    $("brief").scrollTop = $("brief").scrollHeight;
    if (brake.test(spoken) && $("halt").hidden) pause();
  }
  function disconnect() {
    const pc = peer;
    peer = null;
    finishSpeech?.();
    finishSpeech = null;
    pc?.close();
  }
  async function connect(mic) {
    const pc = new RTCPeerConnection();
    peer = pc;
    const events = pc.createDataChannel("oai-events");
    const turns = new Map(),
      pending = new Set();
    let speaking = false;
    const timeout = setTimeout(() => fallback(), 10000);
    function fallback() {
      if (peer !== pc) return;
      clearTimeout(timeout);
      disconnect();
      if (live) {
        before = $("brief").value.trim();
        listen("WebRTC unavailable. ");
      }
    }
    pc.onconnectionstatechange = () => {
      if (["failed", "disconnected", "closed"].includes(pc.connectionState)) fallback();
    };
    events.onopen = () => {
      clearTimeout(timeout);
      if (peer === pc && live)
        note("Live WebRTC is transcribing. Point as you speak. Say “hold on” or press Stop.");
    };
    events.onclose = fallback;
    events.onmessage = (e) => {
      if (peer !== pc) return;
      let event;
      try {
        event = JSON.parse(e.data);
      } catch {
        return;
      }
      const { type, item_id: id } = event;
      if (type === "error" || type === "conversation.item.input_audio_transcription.failed") {
        fallback();
        return;
      }
      if (!id) return;
      if (type === "input_audio_buffer.speech_started") speaking = true;
      if (type === "input_audio_buffer.speech_stopped" || type === "input_audio_buffer.committed")
        speaking = false;
      if (type === "input_audio_buffer.speech_started" || type === "input_audio_buffer.committed") {
        if (!turns.has(id)) turns.set(id, "");
        pending.add(id);
        return;
      }
      if (type === "conversation.item.input_audio_transcription.delta") {
        turns.set(id, (turns.get(id) || "") + (event.delta || ""));
        pending.add(id);
      } else if (type === "conversation.item.input_audio_transcription.completed") {
        turns.set(id, event.transcript || "");
        pending.delete(id);
      } else return;
      updateSpeech([...turns.values()].join(" "));
      if (!pending.size) finishSpeech?.();
    };
    try {
      pc.addTrack(mic.getAudioTracks()[0], mic);
      await pc.setLocalDescription(await pc.createOffer());
      if (peer !== pc) return;
      const answer = await post("realtime/offer", { sdp: pc.localDescription.sdp, api_key: apiKey || null });
      if (peer !== pc) return;
      if (!answer.connected || !answer.answer_sdp) throw Error("No connection");
      await pc.setRemoteDescription({ type: "answer", sdp: answer.answer_sdp });
      if (peer === pc)
        pc.finish = () => {
          if (!pending.size || !$("halt").hidden) return;
          if (events.readyState === "open" && speaking)
            events.send(JSON.stringify({ type: "input_audio_buffer.commit" }));
          return new Promise((resolve) => {
            finishSpeech = resolve;
            setTimeout(resolve, 1800);
          });
        };
    } catch {
      fallback();
    }
  }
  function listen(prefix = "") {
    const Reader = window.SpeechRecognition || window.webkitSpeechRecognition;
    const manual = () =>
      note(prefix + "Recording up to 60 seconds. Press Stop to finish. Live transcription is unavailable.");
    if (!Reader || mode === "deterministic") {
      manual();
      return;
    }
    note(prefix + "Recording up to 60 seconds. Say “hold on” to pause or press Stop.");
    speech = new Reader();
    speech.continuous = true;
    speech.interimResults = true;
    speech.onerror = () => {
      if (live) manual();
    };
    speech.onresult = (e) => {
      if (live && e.target === speech) updateSpeech(Array.from(e.results, (r) => r[0].transcript).join(" "));
    };
    try {
      speech.start();
    } catch {
      manual();
      speech = null;
    }
  }
  function waveform() {
    const analyser = audioContext.createAnalyser();
    analyser.fftSize = 256;
    audioContext.createMediaStreamSource(stream).connect(analyser);
    const buf = new Float32Array(analyser.fftSize),
      g = $("wave").getContext("2d");
    let quiet;
    function paint() {
      if (!live) return;
      analyser.getFloatTimeDomainData(buf);
      const rms = Math.sqrt(buf.reduce((n, x) => n + x * x, 0) / buf.length);
      prosody.peak_rms = Math.max(rms, prosody.peak_rms);
      if (rms < 0.03) quiet ??= Date.now();
      else if (quiet) {
        const gap = Date.now() - quiet;
        if (gap > 360) {
          prosody.hesitation_count++;
          prosody.max_pause_ms = Math.max(prosody.max_pause_ms, gap);
        }
        quiet = null;
      }
      g.clearRect(0, 0, 128, 44);
      g.fillStyle = "#cc2235";
      for (let i = 0; i < 25; i++) {
        let h = Math.min(42, 3 + Math.abs(buf[10 * i]) * 170);
        g.fillRect(i * 5, 22 - h / 2, 3, h);
      }
      requestAnimationFrame(paint);
    }
    paint();
  }
  function stop() {
    if (!live) return;
    live = false;
    clearTimeout(timer);
    speech?.abort();
    speech = null;
    prosody.duration_ms = Date.now() - startTime;
    frame();
    $("mic").disabled = true;
    note("Preparing recording…");
    const finishing = peer?.finish?.();
    if (!finishing) disconnect();
    recordedClip = Promise.all([finishClip?.(), finishing])
      .then(([video]) => video)
      .finally(disconnect);
    finishClip = null;
    if (recorder.state !== "inactive") recorder.stop();
    stopTracks(stream);
  }
  $("mic").onclick = async () => {
    if (live) {
      stop();
      return;
    }
    $("mic").disabled = true;
    state(true);
    note("Allow microphone access to record your instructions.");
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      recorder = new MediaRecorder(stream);
      audioContext = new AudioContext();
      const chunks = [];
      recorder.ondataavailable = (e) => {
        if (e.data.size) chunks.push(e.data);
      };
      recorder.onstop = async () => {
        if (live) stop();
        try {
          clip = await recordedClip;
          recordedClip = null;
          audio = await audioWav(audioContext, chunks).catch(() => null);
          attachments();
          if (!clip && !audio) note("Recording unavailable. Review the transcript before running.");
          else if (!clip)
            note("Video unavailable. Habit saved audio and still frames. Review the text before running.");
        } catch {
          note("Audio couldn’t be saved. Check the transcript or type your instructions.");
        } finally {
          audioContext.close();
          recorder = null;
          state(false);
          $("mic").disabled = false;
        }
      };
      recorder.start();
      try {
        finishClip = recordViewport(stream);
      } catch {
        finishClip = null;
      }
      clip = recordedClip = null;
      startTime = Date.now();
      live = true;
      spoken = "";
      views = [];
      audio = null;
      before = $("brief").value === current().prompt ? "" : $("brief").value.trim();
      if (!changed) {
        pins = [];
        renderPins();
      }
      $("brief").value = before;
      invalidate();
      $("halt").hidden = true;
      prosody = { peak_rms: 0, hesitation_count: 0, max_pause_ms: 0 };
      $("mic").disabled = false;
      attachments();
      requestAnimationFrame(frame);
      waveform();
      if ($("rtc").checked && mode !== "deterministic" && window.RTCPeerConnection) {
        note("Recording. Wait for Live WebRTC before speaking, or press Stop.");
        connect(stream).catch(() => {
          disconnect();
          if (live) listen("WebRTC unavailable. ");
        });
      } else listen();
      timer = setTimeout(stop, 60000);
    } catch {
      if (live) stop();
      else {
        stopTracks(stream);
        audioContext?.close();
        state(false);
        $("mic").disabled = false;
        note("Microphone unavailable. Check browser permissions or type your instructions.");
      }
    }
  };
  $("camera").onclick = async () => {
    show(
      "Photograph a part",
      '<video id="video" autoplay muted playsinline></video><p id="cameraText">Allow camera access to take one photo.</p><button id="snap" class="primary" disabled>Take photo</button>',
    );
    const video = $("video");
    dialog.addEventListener(
      "close",
      () => {
        stopTracks(camera);
        camera = null;
      },
      { once: true },
    );
    try {
      const cam = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
      if (!dialog.open || video !== $("video")) {
        stopTracks(cam);
        return;
      }
      camera = cam;
      video.srcObject = camera;
      video.onloadeddata = () => {
        if (video !== $("video")) return;
        $("cameraText").textContent = "Astra can use this photo as a reference for your instructions.";
        $("snap").disabled = false;
        $("snap").onclick = () => {
          photo = snapshot(video, 380, Math.round((380 * video.videoHeight) / video.videoWidth));
          dialog.close();
          invalidate();
          attachments();
        };
      };
    } catch {
      if (video === $("video")) {
        video.hidden = true;
        $("snap").hidden = true;
        $("cameraText").textContent =
          "Camera unavailable. Check browser permissions or describe the part in the text box.";
      }
    }
  };
  window.addEventListener("pagehide", () => {
    stop();
    disconnect();
    stopTracks(camera);
    stopTracks(stream);
  });
  return {
    frame,
    clear,
    refresh: attachments,
    pause,
    hasMedia: () => !!(audio || photo || clip),
    needsText: () => mode === "deterministic" && !$("brief").value.trim(),
    shouldPause: (text) => {
      if (!brake.test(text)) return false;
      pause();
      return true;
    },
    get active() {
      return live;
    },
    time: () => (live ? Date.now() - startTime : 0),
    cue: () =>
      live
        ? spoken
            .split(/[!?]|[.,](?!\d)/)
            .at(-1)
            .trim()
            .slice(-80)
        : "",
    async payload() {
      if (mode === "deterministic") return { prosody };
      if (!audio) views = [];
      frame();
      return {
        viewport_frames_b64: clip
          ? mode === "codex"
            ? views.slice(-1)
            : []
          : mode === "codex" && photo
            ? views.slice(-1)
            : views,
        webcam_frame_b64: photo,
        video_b64: clip ? await encodeMedia(clip) : null,
        video_format: clip?.type === "video/mp4" ? "mp4" : "webm",
        audio_b64: clip ? null : audio,
        audio_format: "wav",
        prosody,
      };
    },
  };
})();
$("engine").onclick = () => $("settings").click();
$("settings").onclick = () => {
  show(
    "Settings",
    '<label class="setting">Instruction compiler<select id="provider"><option value="auto">GPT-6.3 Astra · Auto</option>' +
      '<option value="codex">Astra · Codex CLI fallback</option><option value="deterministic">Local compiler</option></select></label>' +
      "<p>Auto uses OpenAI Responses when a key is available. The Codex option also tries your CLI. Both fall back to the local compiler for text and pins.</p>" +
      '<label class="setting" id="keyLabel">OpenAI API key<input type="password" autocomplete="off" id="key" placeholder="Optional"></label>' +
      '<p id="keyHelp">This key stays in memory for the page session. Your server can also supply a key. Astra receives your instructions, pins and attached media when you run a comparison.</p>' +
      '<label class="setting row"><input type="checkbox" id="lock">Lock parameters in protected zones</label>' +
      "<p>When you say “protect the flange,” Habit also freezes the original flange dimensions.</p>" +
      '<label id="fastLabel" class="setting row"><input type="checkbox" id="fast">Use Fast mode for Astra</label>' +
      '<p id="fastHelp">Requests the Fast service tier for comparisons. Additional charges may apply.</p>' +
      '<button id="save" class="primary">Done</button>',
  );
  $("provider").value = mode;
  $("key").value = apiKey;
  $("lock").checked = locked;
  $("fast").checked = fastTier;
  function toggle() {
    const local = $("provider").value === "deterministic";
    for (const id of ["keyLabel", "keyHelp", "fastLabel", "fastHelp"]) $(id).hidden = local;
  }
  toggle();
  $("provider").onchange = toggle;
  $("save").onclick = () => {
    if (locked !== $("lock").checked) {
      if (step !== 1) setStep(1);
      invalidate();
    }
    locked = $("lock").checked;
    mode = $("provider").value;
    apiKey = $("key").value.trim();
    fastTier = $("fast").checked;
    const local = mode === "deterministic";
    $("rtc").parentElement.hidden = local;
    if (local) $("rtc").checked = false;
    $("engine").innerHTML =
      (local ? "Local compiler" : "GPT-6.3 Astra · " + (mode === "auto" ? "Auto" : "CLI fallback")) +
      icon("down");
    capture.refresh();
    dialog.close();
  };
};
