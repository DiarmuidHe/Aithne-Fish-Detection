import { request } from './client';
import type { Job, SystemStatus } from './types';

export interface DetectionModel {
  id: string;
  label: string;
  description: string;
  available: boolean;
  unavailable_reason: string | null;
}

export function fetchDetectionModels(): Promise<DetectionModel[]> {
  return request<DetectionModel[]>('/system/detection-models');
}

export function fetchSystemStatus(): Promise<SystemStatus> {
  return request<SystemStatus>('/system/status');
}

export function fetchJob(jobId: string): Promise<Job> {
  return request<Job>(`/jobs/${encodeURIComponent(jobId)}`);
}
