export type QualityPreset = "fast" | "balanced" | "high";
export type VramProfile =
  | "low_4gb"
  | "low_6gb"
  | "standard_8gb"
  | "high_16gb"
  | "ultra_24gb";
export type TrainerBackend = "gsplat" | "opensplat";

export interface TaskAsset {
  id: string;
  kind: "ply" | "spz" | "splat" | "cameras" | "training_zip" | "thumbnail" | "metadata";
  filename: string;
  size_bytes: number;
  sha256: string | null;
  download_url: string;
}

export interface TaskRecord {
  id: string;
  project_id: string;
  name: string;
  preset: QualityPreset;
  vram_profile: VramProfile;
  trainer_backend: TrainerBackend;
  status: string;
  stage_message: string | null;
  progress: number;
  image_count: number;
  registered_images: number | null;
  splat_count: number | null;
  error_message: string | null;
  viewer_url: string;
  assets: TaskAsset[];
  created_at: string;
}

export class WebSplatApi {
  readonly baseUrl: string;
  readonly apiKey: string;

  constructor(baseUrl: string, apiKey: string) {
    this.baseUrl = baseUrl.replace(/\/+$/, "");
    this.apiKey = apiKey;
  }

  private async req<T>(path: string, init?: RequestInit): Promise<T> {
    const headers = new Headers(init?.headers);
    headers.set("X-API-Key", this.apiKey);
    if (!(init?.body instanceof FormData) && !headers.has("Content-Type")) {
      headers.set("Content-Type", "application/json");
    }
    const res = await fetch(`${this.baseUrl}${path}`, { ...init, headers });
    if (!res.ok) {
      throw new Error(`API ${res.status}: ${await res.text()}`);
    }
    return (res.status === 204 ? undefined : await res.json()) as T;
  }

  ensureDefaultProject(): Promise<{ id: string }> {
    return this.req("/api/v1/projects", {
      method: "POST",
      body: JSON.stringify({ name: "Aalaapi-Sky Missions", external_id: "default-console" }),
    });
  }

  listTasks(): Promise<TaskRecord[]> {
    return this.req("/api/v1/tasks");
  }

  getTask(taskId: string): Promise<TaskRecord> {
    return this.req(`/api/v1/tasks/${taskId}`);
  }

  createTask(body: {
    project_id: string;
    name: string;
    preset: QualityPreset;
    vram_profile: VramProfile;
    trainer_backend: TrainerBackend;
  }): Promise<TaskRecord> {
    return this.req("/api/v1/tasks", { method: "POST", body: JSON.stringify(body) });
  }

  async uploadFiles(taskId: string, files: File[]): Promise<TaskRecord> {
    const form = new FormData();
    for (const file of files) {
      form.append("files", file, file.name);
    }
    return this.req(`/api/v1/tasks/${taskId}/upload`, { method: "POST", body: form });
  }

  commitTask(taskId: string): Promise<TaskRecord> {
    return this.req(`/api/v1/tasks/${taskId}/commit`, { method: "POST" });
  }

  cancelTask(taskId: string): Promise<TaskRecord> {
    return this.req(`/api/v1/tasks/${taskId}/cancel`, { method: "POST" });
  }

  deleteTask(taskId: string): Promise<void> {
    return this.req(`/api/v1/tasks/${taskId}`, { method: "DELETE" });
  }

  assetUrl(taskId: string, filename: string): string {
    return `${this.baseUrl}/api/v1/tasks/${taskId}/assets/${encodeURIComponent(
      filename
    )}?api_key=${encodeURIComponent(this.apiKey)}`;
  }

  subscribeEvents(taskId: string, onEvent: (ev: Record<string, unknown>) => void): () => void {
    const url = `${this.baseUrl}/api/v1/tasks/${taskId}/events?api_key=${encodeURIComponent(
      this.apiKey
    )}`;
    const es = new EventSource(url);
    es.onmessage = (m) => {
      try {
        onEvent(JSON.parse(m.data));
      } catch {
        // Ignore malformed messages
      }
    };
    return () => es.close();
  }
}
