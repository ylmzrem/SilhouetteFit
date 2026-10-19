import type { BodyMeasurements, SilhouetteResponse, Garment, TryOnRequest, TryOnResponse } from '../types';

const API_BASE_URL = 'http://127.0.0.1:8000/api';

export const api = {
  /**
   * System health check
   */
  async checkHealth(): Promise<{ status: string; message: string }> {
    try {
      const res = await fetch(`${API_BASE_URL}/health`);
      if (!res.ok) throw new Error('Server did not respond');
      return await res.json();
    } catch (err: any) {
      throw new Error(`Unable to connect to server: ${err.message || 'Please ensure the Python FastAPI backend service is running.'}`);
    }
  },

  /**
   * Parametric silhouette generation request
   */
  async generateSilhouette(measurements: BodyMeasurements): Promise<SilhouetteResponse> {
    try {
      const res = await fetch(`${API_BASE_URL}/silhouette`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(measurements),
      });
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || 'An error occurred while computing silhouette');
      }
      return await res.json();
    } catch (err: any) {
      throw new Error(err.message || 'Failed to communicate with silhouette service');
    }
  },

  /**
   * Sample garment catalog
   */
  async getGarments(): Promise<Garment[]> {
    try {
      const res = await fetch(`${API_BASE_URL}/garments`);
      if (!res.ok) {
        throw new Error('Failed to retrieve garment catalog');
      }
      const data = await res.json();
      return data.items || [];
    } catch (err: any) {
      throw new Error(err.message || 'An issue occurred while loading catalog data');
    }
  },

  /**
   * Custom garment upload (PNG, JPEG, WebP)
   */
  async uploadGarment(file: File, category: string = 'tshirt'): Promise<any> {
    const formData = new FormData();
    formData.append('file', file);
    formData.append('category', category);

    try {
      const res = await fetch(`${API_BASE_URL}/garments/upload`, {
        method: 'POST',
        body: formData,
      });
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || 'An error occurred while uploading image');
      }
      return await res.json();
    } catch (err: any) {
      throw new Error(err.message || 'Failed to transfer image to server');
    }
  },

  /**
   * Virtual try-on (TPS deformation)
   */
  async executeTryOn(request: TryOnRequest): Promise<TryOnResponse> {
    try {
      const res = await fetch(`${API_BASE_URL}/try-on`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      });
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || 'An error occurred while computing virtual try-on');
      }
      return await res.json();
    } catch (err: any) {
      throw new Error(err.message || 'Could not reach virtual try-on service');
    }
  },
};
