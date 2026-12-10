/**
 * Zero-dependency TypeScript client for Aalaapi-Sky -> Splat Service integration.
 */

export type QualityPreset = "fast" | "balanced" | "high";
export type VramProfile =
  | "low_4gb"
  | "low_6gb"
  | "standard_8gb"
  | "high_16gb"
  | "ultra_24gb";
export type TrainerBackend = "gsplat" | "opensplat";

export type TaskStatus =
  | "created"
  | "uploading"
  | "queued"
  | "ingesting"
  | "sfm"
  | "training"
  | "exporting"
  | "completed"
  | "failed"
  | "canceled";

export interface SplatAsset {
  id: string;
  kind: "ply" | "spz" | "splat" | "cameras" | "training_zip" | "thumbnail" | "metadata";
  filename: string;
  size_bytes: number;
  sha256: string | null;
  download_url: string;
}

export interface SplatTask {
  id: string;
  project_id: string;
  name: string;
  preset: QualityPreset;
  vram_profile: VramProfile;
  trainer_backend: TrainerBackend;
  options: Record<string, unknown>;
  status: TaskStatus;
  stage_message: string | null;
  progress: number;
  image_count: number;
  registered_images: number | null;
  splat_count: number | null;
  webhook_url: string | null;
  error_message: string | null;
  viewer_url: string;
  assets: SplatAsset[];
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
}

export interface SplatEvent {
  type: "snapshot" | "progress" | "log";
  status?: TaskStatus;
  progress?: number;
  stage_message?: string;
  message?: string;
}

export interface SplatClientOptions {
  baseUrl: string;
  apiKey: string;
}

export class AalaapiSplatClient {
  private readonly baseUrl: string;
  private readonly apiKey: string;

  constructor(options: SplatClientOptions) {
    this.baseUrl = options.baseUrl.replace(/\/+$/, "");
    this.apiKey = options.apiKey;
  }

  private async request<T>(path: string, init?: RequestInit): Promise<T> {
    const headers = new Headers(init?.headers);
    headers.set("X-API-Key", this.apiKey);
    if (!(init?.body instanceof FormData) && !headers.has("Content-Type")) {
      headers.set("Content-Type", "application/json");
    }

    const res = await fetch(`${this.baseUrl}${path}`, { ...init, headers });
    if (!res.ok) {
      const detail = await res.text();
      throw new Error(`Splat API error (${res.status}): ${detail}`);
    }
    if (res.status === 204) {
      return undefined as T;
    }
    return (await res.json()) as T;
  }

  async ensureProject(name: string, externalId?: string): Promise<{ id: string; name: string }> {
    return this.request("/api/v1/projects", {
      method: "POST",
      body: JSON.stringify({ name, external_id: externalId ?? null }),
    });
  }

  async createTask(params: {
    projectId: string;
    name: string;
    preset?: QualityPreset;
    vramProfile?: VramProfile;
    trainerBackend?: TrainerBackend;
    webhookUrl?: string;
    options?: Record<string, unknown>;
  }): Promise<SplatTask> {
    return this.request("/api/v1/tasks", {
      method: "POST",
      body: JSON.stringify({
        project_id: params.projectId,
        name: params.name,
        preset: params.preset ?? "balanced",
        vram_profile: params.vramProfile ?? "standard_8gb",
        trainer_backend: params.trainerBackend ?? "gsplat",
        webhook_url: params.webhookUrl ?? null,
        options: params.options ?? {},
      }),
    });
  }

  /**
   * Upload drone JPG/DNG files directly via multipart or presigned S3 PUT URLs.
   */
  async uploadPhotos(
    taskId: string,
    files: File[],
    mode: "presigned" | "direct" = "direct"
  ): Promise<void> {
    if (mode === "direct") {
      const form = new FormData();
      for (const file of files) {
        form.append("files", file, file.name);
      }
      await this.request(`/api/v1/tasks/${taskId}/upload`, {
        method: "POST",
        body: form,
      });
      return;
    }

    const { uploads } = await this.request<{
      uploads: Array<{ filename: string; upload_url: string }>;
    }>(`/api/v1/tasks/${taskId}/upload-urls`, {
      method: "POST",
      body: JSON.stringify({ filenames: files.map((f) => f.name) }),
    });

    const byName = new Map(files.map((f) => [f.name, f]));
    for (const item of uploads) {
      const file = byName.get(item.filename);
      if (!file) continue;
      const putRes = await fetch(item.upload_url, { method: "PUT", body: file });
      if (!putRes.ok) {
        throw new Error(`Failed presigned upload for ${item.filename} (${putRes.status})`);
      }
    }
  }

  async commitTask(taskId: string): Promise<SplatTask> {
    return this.request(`/api/v1/tasks/${taskId}/commit`, { method: "POST" });
  }

  async listTasks(projectId?: string): Promise<SplatTask[]> {
    const q = projectId ? `?project_id=${encodeURIComponent(projectId)}` : "";
    return this.request(`/api/v1/tasks${q}`);
  }

  async getTask(taskId: string): Promise<SplatTask> {
    return this.request(`/api/v1/tasks/${taskId}`);
  }

  async cancelTask(taskId: string): Promise<SplatTask> {
    return this.request(`/api/v1/tasks/${taskId}/cancel`, { method: "POST" });
  }

  async deleteTask(taskId: string): Promise<void> {
    await this.request(`/api/v1/tasks/${taskId}`, { method: "DELETE" });
  }

  subscribeToEvents(
    taskId: string,
    onEvent: (event: SplatEvent) => void,
    onError?: (err: Event) => void
  ): () => void {
    const url = `${this.baseUrl}/api/v1/tasks/${taskId}/events?api_key=${encodeURIComponent(
      this.apiKey
    )}`;
    const es = new EventSource(url);
    es.onmessage = (msg) => {
      try {
        onEvent(JSON.parse(msg.data) as SplatEvent);
      } catch {
        // Ignore malformed SSE lines
      }
    };
    if (onError) {
      es.onerror = onError;
    }
    return () => es.close();
  }

  getAssetUrl(task: SplatTask, filename: string): string {
    return `${this.baseUrl}/api/v1/tasks/${task.id}/assets/${encodeURIComponent(
      filename
    )}?api_key=${encodeURIComponent(this.apiKey)}`;
  }

  getViewerEmbedUrl(task: SplatTask): string {
    const u = new URL(task.viewer_url);
    u.searchParams.set("api", this.baseUrl);
    u.searchParams.set("api_key", this.apiKey);
    return u.toString();
  }
}
