import type { UploadOptions } from '@/api/types';

/** How long to wait for a browser to read a file it may not understand. */
const PROBE_TIMEOUT_MS = 5000;

export function clock(seconds: number): string {
  const whole = Math.round(seconds);
  const parts = [Math.floor(whole / 3600), Math.floor((whole % 3600) / 60), whole % 60];
  const [hours, minutes, rest] = parts;
  const tail = String(rest).padStart(2, '0');
  return hours > 0 ? `${hours}:${String(minutes).padStart(2, '0')}:${tail}` : `${minutes}:${tail}`;
}

/**
 * The length of a video on this computer, or null when the browser cannot tell.
 * Browsers do not open AVI or most MKV files, which the server checks instead.
 */
export function localDuration(file: File): Promise<number | null> {
  return new Promise((resolve) => {
    const video = document.createElement('video');
    const url = URL.createObjectURL(file);
    const finish = (seconds: number | null) => {
      window.clearTimeout(timer);
      video.removeAttribute('src');
      URL.revokeObjectURL(url);
      resolve(seconds);
    };
    const timer = window.setTimeout(() => finish(null), PROBE_TIMEOUT_MS);
    video.preload = 'metadata';
    video.onloadedmetadata = () => finish(Number.isFinite(video.duration) ? video.duration : null);
    video.onerror = () => finish(null);
    video.src = url;
  });
}

/**
 * Why this file would be refused, before anyone waits for it to upload. The server
 * makes the same checks on what it receives; this only saves time.
 */
export function refusal(
  file: File,
  seconds: number | null,
  limits: UploadOptions | undefined,
): string | null {
  if (!limits) return null;
  if (file.size > limits.max_bytes) {
    return `This file is ${gigabytes(file.size)}. The limit is ${gigabytes(limits.max_bytes)}.`;
  }
  const longest = limits.max_duration_seconds;
  // One second of grace, the same as the server gives.
  if (longest !== null && seconds !== null && seconds > longest + 1) {
    return (
      `This video is ${clock(seconds)} long. The limit is ${clock(longest)}. ` +
      'Trim it or split it into shorter parts first.'
    );
  }
  return null;
}

function gigabytes(bytes: number): string {
  return `${Number((bytes / 1024 ** 3).toFixed(1))} GB`;
}
