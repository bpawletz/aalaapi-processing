import {
  QualityPreset,
  TaskRecord,
  TrainerBackend,
  VramProfile,
  WebSplatApi,
} from "./api";

export function mountDashboard(root: HTMLElement): void {
  const defaultApiUrl =
    localStorage.getItem("splat_api_url") ||
    import.meta.env.VITE_API_BASE_URL ||
    "http://localhost:8100";
  const defaultApiKey = localStorage.getItem("splat_api_key") || "change-me-local-dev-key";

  root.innerHTML = `
    <main class="shell">
      <header class="header">
        <div>
          <h1>Aalaapi-Sky Splat Console</h1>
          <p class="subtitle">WebODM-inspired 3D Gaussian Splatting pipeline (COLMAP/GLOMAP + gsplat)</p>
        </div>
        <div class="row">
          <label>
            API URL
            <input id="cfg-url" type="text" value="${defaultApiUrl}" />
          </label>
          <label>
            API Key
            <input id="cfg-key" type="password" value="${defaultApiKey}" />
          </label>
          <button id="btn-refresh" class="btn" type="button" style="margin-top: 20px;">Refresh</button>
        </div>
      </header>

      <section class="card">
        <h2 style="margin-top: 0;">New Drone Splat Task</h2>
        <form id="new-task-form">
          <div class="grid-3">
            <label>
              Task Name
              <input id="task-name" type="text" placeholder="e.g. North Ridge Orbit" required />
            </label>
            <label>
              Quality Preset
              <select id="task-preset">
                <option value="fast">Fast (7k iters)</option>
                <option value="balanced" selected>Balanced (15k iters)</option>
                <option value="high">High Detail (30k iters)</option>
              </select>
            </label>
            <label>
              GPU VRAM Profile
              <select id="task-vram">
                <option value="low_4gb">Low (4 GB VRAM — 1024px / 300k)</option>
                <option value="low_6gb">Low-Mid (6 GB VRAM — 1280px / 500k)</option>
                <option value="standard_8gb" selected>Standard (8 GB VRAM — 1600px / 1M)</option>
                <option value="high_16gb">High (16 GB VRAM — 2400px / 2.5M)</option>
                <option value="ultra_24gb">Ultra (24 GB+ VRAM — 3840px / 5M)</option>
              </select>
            </label>
            <label>
              Trainer Backend
              <select id="task-trainer">
                <option value="gsplat" selected>gsplat (Apache-2.0, Default)</option>
                <option value="opensplat">OpenSplat (Optional Adapter)</option>
              </select>
            </label>
          </div>

          <div id="dropzone" class="dropzone" tabindex="0" role="button" aria-label="Select or drop drone photos">
            <input id="file-input" type="file" multiple accept=".jpg,.jpeg,.dng,.png" hidden />
            <strong id="file-summary">Drop drone JPG / DNG photos here, or click to browse</strong>
            <p class="subtitle">Oblique &amp; orbit shots with EXIF GPS recommended (minimum 3 photos)</p>
          </div>

          <div class="row">
            <button id="btn-submit" class="btn primary" type="submit">Upload &amp; Start Pipeline</button>
            <span id="form-status" class="subtitle" role="status" aria-live="polite"></span>
          </div>
        </form>
      </section>

      <section>
        <h2>Tasks</h2>
        <div id="task-list"></div>
      </section>
    </main>
  `;

  const urlInput = root.querySelector("#cfg-url") as HTMLInputElement;
  const keyInput = root.querySelector("#cfg-key") as HTMLInputElement;
  const form = root.querySelector("#new-task-form") as HTMLFormElement;
  const fileInput = root.querySelector("#file-input") as HTMLInputElement;
  const dropzone = root.querySelector("#dropzone") as HTMLElement;
  const fileSummary = root.querySelector("#file-summary") as HTMLElement;
  const formStatus = root.querySelector("#form-status") as HTMLElement;
  const submitBtn = root.querySelector("#btn-submit") as HTMLButtonElement;
  const taskListEl = root.querySelector("#task-list") as HTMLElement;

  let selectedFiles: File[] = [];
  const activeStreams = new Map<string, () => void>();
  const taskLogs = new Map<string, string[]>();

  const getApi = (): WebSplatApi => {
    localStorage.setItem("splat_api_url", urlInput.value.trim());
    localStorage.setItem("splat_api_key", keyInput.value.trim());
    return new WebSplatApi(urlInput.value.trim(), keyInput.value.trim());
  };

  const setFiles = (files: FileList | File[]) => {
    selectedFiles = Array.from(files);
    fileSummary.textContent = selectedFiles.length
      ? `${selectedFiles.length} drone photo(s) selected`
      : "Drop drone JPG / DNG photos here, or click to browse";
  };

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("active");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("active"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("active");
    if (e.dataTransfer?.files) setFiles(e.dataTransfer.files);
  });
  fileInput.addEventListener("change", () => {
    if (fileInput.files) setFiles(fileInput.files);
  });

  const renderTasks = (tasks: TaskRecord[], api: WebSplatApi) => {
    if (!tasks.length) {
      taskListEl.innerHTML = `<div class="card"><p class="subtitle">No splat tasks yet. Upload a drone photo set above to begin.</p></div>`;
      return;
    }

    taskListEl.innerHTML = tasks
      .map((t) => {
        const logs = (taskLogs.get(t.id) || []).slice(-60).join("\n");
        const viewerHref = `/viewer/${t.id}?api=${encodeURIComponent(
          api.baseUrl
        )}&api_key=${encodeURIComponent(api.apiKey)}`;
        const assetButtons = t.assets
          .filter((a) => ["spz", "splat", "ply", "training_zip"].includes(a.kind))
          .map(
            (a) =>
              `<a class="btn" href="${api.assetUrl(t.id, a.filename)}" download="${a.filename}">Download ${a.filename}</a>`
          )
          .join("");

        return `
          <article class="card" data-task-id="${t.id}">
            <div class="task-header">
              <div>
                <strong>${t.name}</strong>
                <div class="subtitle">
                  ${t.image_count} photos · ${t.preset} · ${t.vram_profile} · ${t.trainer_backend}
                  ${t.splat_count ? `· ${t.splat_count.toLocaleString()} Gaussians` : ""}
                </div>
              </div>
              <span class="badge ${t.status}">${t.status}</span>
            </div>

            <progress class="task-progress" max="100" value="${t.progress}" aria-label="Task ${t.name} progress"></progress>
            <div class="subtitle" role="status">${t.stage_message ?? t.error_message ?? ""} (${Math.round(t.progress)}%)</div>

            <div class="row" style="margin-top: 12px;">
              ${t.status === "completed" ? `<a class="btn primary" href="${viewerHref}">Open 3D Viewer</a>` : ""}
              ${assetButtons}
              ${!["completed", "failed", "canceled"].includes(t.status) ? `<button class="btn danger" data-action="cancel" data-id="${t.id}" type="button">Cancel</button>` : ""}
              <button class="btn danger" data-action="delete" data-id="${t.id}" type="button">Delete</button>
            </div>
            ${logs ? `<pre class="log-console">${logs}</pre>` : ""}
          </article>
        `;
      })
      .join("");

    taskListEl.querySelectorAll("button[data-action]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const id = btn.getAttribute("data-id")!;
        const action = btn.getAttribute("data-action");
        if (action === "cancel") await api.cancelTask(id);
        if (action === "delete") await api.deleteTask(id);
        await refresh();
      });
    });

    // Subscribe to SSE for active tasks
    for (const t of tasks) {
      const active = !["completed", "failed", "canceled"].includes(t.status);
      if (active && !activeStreams.has(t.id)) {
        const unsub = api.subscribeEvents(t.id, (ev) => {
          if (ev.type === "log" && typeof ev.message === "string") {
            const arr = taskLogs.get(t.id) || [];
            arr.push(ev.message);
            taskLogs.set(t.id, arr);
          }
          void refresh();
        });
        activeStreams.set(t.id, unsub);
      } else if (!active && activeStreams.has(t.id)) {
        activeStreams.get(t.id)?.();
        activeStreams.delete(t.id);
      }
    }
  };

  const refresh = async () => {
    const api = getApi();
    try {
      const tasks = await api.listTasks();
      renderTasks(tasks, api);
    } catch (err) {
      taskListEl.innerHTML = `<div class="card"><p class="subtitle">Could not reach API at ${api.baseUrl}: ${
        err instanceof Error ? err.message : String(err)
      }</p></div>`;
    }
  };

  root.querySelector("#btn-refresh")?.addEventListener("click", () => void refresh());

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (selectedFiles.length < 3) {
      formStatus.textContent = "Please select at least 3 drone photos.";
      return;
    }

    const api = getApi();
    submitBtn.disabled = true;
    formStatus.textContent = "Creating task...";
    try {
      const project = await api.ensureDefaultProject();
      const name = (root.querySelector("#task-name") as HTMLInputElement).value.trim();
      const preset = (root.querySelector("#task-preset") as HTMLSelectElement).value as QualityPreset;
      const vram_profile = (root.querySelector("#task-vram") as HTMLSelectElement)
        .value as VramProfile;
      const trainer_backend = (root.querySelector("#task-trainer") as HTMLSelectElement)
        .value as TrainerBackend;

      const task = await api.createTask({
        project_id: project.id,
        name,
        preset,
        vram_profile,
        trainer_backend,
      });

      formStatus.textContent = `Uploading ${selectedFiles.length} photos...`;
      await api.uploadFiles(task.id, selectedFiles);

      formStatus.textContent = "Committing task to GPU queue...";
      await api.commitTask(task.id);

      formStatus.textContent = "Task queued!";
      form.reset();
      setFiles([]);
      await refresh();
    } catch (err) {
      formStatus.textContent = `Error: ${err instanceof Error ? err.message : String(err)}`;
    } finally {
      submitBtn.disabled = false;
    }
  });

  void refresh();
}
