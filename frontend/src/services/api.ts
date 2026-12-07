import type {
  BodyMeasurements,
  SilhouetteResponse,
  Garment,
  TryOnRequest,
  TryOnResponse,
  UploadResponse,
} from '../types';

const API_BASE_URL: string = import.meta.env.VITE_API_URL ?? '/api';

/** Error carrying the HTTP status, so callers can react to e.g. 404 differently. */
export class ApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

export const isAbortError = (err: unknown): boolean =>
  err instanceof DOMException && err.name === 'AbortError';

const errorMessage = (err: unknown, fallback: string): string =>
  err instanceof Error && err.message ? err.message : fallback;

/** fetch + JSON with readable errors; aborts are re-thrown untouched. */
async function request<T>(path: string, init: RequestInit, fallback: string): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE_URL}${path}`, init);
  } catch (err) {
    if (isAbortError(err)) throw err;
    throw new ApiError(
      `Unable to connect to server: ${errorMessage(err, 'Please ensure the Python FastAPI backend service is running.')}`,
      0,
    );
  }
  if (!res.ok) {
    const data: { detail?: unknown } = await res.json().catch(() => ({}));
    const torsoError = Array.isArray(data.detail)
      ? data.detail.find((entry) => entry?.type === 'torso_section')?.msg
      : undefined;
    const detail = typeof data.detail === 'string' ? data.detail
      : typeof torsoError === 'string' ? torsoError
      : Array.isArray(data.detail) ? 'Some values are outside the supported range.' : fallback;
    throw new ApiError(detail, res.status);
  }
  return res.json() as Promise<T>;
}

const postJson = <T>(path: string, body: unknown, fallback: string, signal?: AbortSignal) =>
  request<T>(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  }, fallback);

export const api = {
  /** System health check */
  checkHealth(): Promise<{ status: string; message: string }> {
    return request('/health', {}, 'Server did not respond');
  },

  /** Parametric silhouette generation request */
  generateSilhouette(measurements: BodyMeasurements, signal?: AbortSignal): Promise<SilhouetteResponse> {
    return postJson('/silhouette', measurements, 'An error occurred while computing silhouette', signal);
  },

  /** Sample garment catalog */
  async getGarments(): Promise<Garment[]> {
    const data = await request<{ items?: Garment[] }>('/garments', {}, 'Failed to retrieve garment catalog');
    return data.items ?? [];
  },

  /** Custom garment upload (PNG, JPEG, WebP); the server removes plain backgrounds. */
  uploadGarment(file: File, category: string = 'tshirt'): Promise<UploadResponse> {
    const formData = new FormData();
    formData.append('file', file);
    formData.append('category', category);
    return request('/garments/upload', { method: 'POST', body: formData }, 'An error occurred while uploading image');
  },

  /** Virtual try-on (TPS deformation, size recommendation and fit map) */
  executeTryOn(req: TryOnRequest, signal?: AbortSignal): Promise<TryOnResponse> {
    return postJson('/try-on', req, 'An error occurred while computing virtual try-on', signal);
  },
};
