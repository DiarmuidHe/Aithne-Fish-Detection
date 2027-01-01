import { ApiError, postJson, request, requestWithResponse, toQuery, type QueryValue } from './client';
import type {
  BatchResponse,
  LibraryAnalyticsRow,
  LiveSession,
  TrackClip,
  TrackSummary,
  TrackThumbnail,
  UploadOptions,
  UploadTicket,
  Video,
  VideoAnalytics,
  VideoAnnotation,
  VideoAnnotationStarted,
  VideoFacets,
  VideoListRow,
  VideoPage,
  VideoSummary,
} from './types';

export type ExportKind = 'summary' | 'accepted-tracks' | 'all-tracks' | 'detections';

export const EXPORT_KINDS: { kind: ExportKind; label: string }[] = [
  { kind: 'summary', label: 'Summaries' },
  { kind: 'accepted-tracks', label: 'Accepted tracks' },
  { kind: 'all-tracks', label: 'All tracks' },
  { kind: 'detections', label: 'Observations' },
];

/** The list stays a bare array; the totals arrive as headers. */
export async function fetchVideos(
  params: Record<string, QueryValue | QueryValue[]>,
): Promise<VideoPage> {
  const { data, response } = await requestWithResponse<VideoListRow[]>(
    `/videos${toQuery(params)}`,
  );
  return {
    rows: data,
    total: Number(response.headers.get('X-Total-Count') ?? data.length),
    filtered: Number(response.headers.get('X-Filtered-Count') ?? data.length),
  };
}

export function fetchFacets(): Promise<VideoFacets> {
  return request<VideoFacets>('/videos/facets');
}

export function fetchVideo(videoId: string): Promise<Video> {
  return request<Video>(`/videos/${encodeURIComponent(videoId)}`);
}

/** The live session a recording came from; 404 for an ordinary upload. */
export function fetchSourceSession(videoId: string): Promise<LiveSession> {
  return request<LiveSession>(`/videos/${encodeURIComponent(videoId)}/source-session`);
}

export function fetchSummary(videoId: string): Promise<VideoSummary> {
  return request<VideoSummary>(`/videos/${encodeURIComponent(videoId)}/summary`);
}

export function fetchTrackSummaries(
  videoId: string,
  params: Record<string, QueryValue | QueryValue[]> = {},
): Promise<TrackSummary[]> {
  return request<TrackSummary[]>(
    `/videos/${encodeURIComponent(videoId)}/track-summaries${toQuery(params)}`,
  );
}

export function fetchVideoAnalytics(videoId: string): Promise<VideoAnalytics> {
  return request<VideoAnalytics>(`/analytics/videos/${encodeURIComponent(videoId)}`);
}

export function fetchLibraryAnalytics(): Promise<LibraryAnalyticsRow[]> {
  return request<LibraryAnalyticsRow[]>('/analytics/videos');
}

export function startProcessing(videoId: string, modelId?: string) {
  return request(`/videos/${encodeURIComponent(videoId)}/process${toQuery({ model_id: modelId })}`, {
    method: 'POST',
  });
}

export function deleteVideo(videoId: string): Promise<void> {
  return request(`/videos/${encodeURIComponent(videoId)}`, { method: 'DELETE' });
}

/** True while the server is still drawing this video's annotated copy. */
export function isAnnotating(video: Pick<Video, 'annotation_state'>): boolean {
  return video.annotation_state === 'working' || video.annotation_state === 'joining';
}

export function annotateVideo(videoId: string): Promise<VideoAnnotation | VideoAnnotationStarted> {
  return request<VideoAnnotation | VideoAnnotationStarted>(`/videos/${encodeURIComponent(videoId)}/annotate`, {
    method: 'POST',
  });
}

export function fetchFishClips(videoId: string): Promise<TrackClip[]> {
  return request<TrackClip[]>(`/videos/${encodeURIComponent(videoId)}/fish-clips`);
}

const CLIP_POLL_MS = 5_000;

/** Resolves when every clip is ready, including those the server cuts in the background. */
export async function generateFishClips(videoId: string): Promise<TrackClip[]> {
  const path = `/videos/${encodeURIComponent(videoId)}/fish-clips`;
  let { data, response } = await requestWithResponse<TrackClip[]>(path, { method: 'POST' });
  while (response.headers.get('X-Clips-State') === 'cutting') {
    await new Promise((resolve) => window.setTimeout(resolve, CLIP_POLL_MS));
    ({ data, response } = await requestWithResponse<TrackClip[]>(path));
  }
  if (response.headers.get('X-Clips-State') === 'failed') {
    throw new Error(`Only ${data.length} clips could be cut. Generate them again to continue.`);
  }
  return data;
}

/**
 * Every fish preview for a video, generating any that are missing. Asked once per
 * video rather than once per row: the server reads the source in a single pass, so
 * one request costs barely more than one thumbnail would.
 */
export function fetchTrackThumbnails(videoId: string): Promise<TrackThumbnail[]> {
  return request<TrackThumbnail[]>(`/videos/${encodeURIComponent(videoId)}/thumbnails`);
}

export function fetchUploadOptions(): Promise<UploadOptions> {
  return request<UploadOptions>('/videos/upload-options');
}

/**
 * Send one video. On AWS the file goes straight to the storage bucket and the
 * server then checks what arrived; elsewhere it goes to the server itself.
 */
export async function uploadVideo(
  file: File,
  cameraId: string,
  syncToCvat = false,
  onProgress?: (fraction: number) => void,
): Promise<Video> {
  const { direct } = await fetchUploadOptions();
  if (!direct) return uploadToServer(file, cameraId, syncToCvat);

  const ticket = await postJson<UploadTicket>('/videos/uploads', {
    filename: file.name,
    size_bytes: file.size,
  });
  await sendToBucket(ticket, file, onProgress);
  return postJson<Video>(`/videos/uploads/${encodeURIComponent(ticket.upload_id)}/complete`, {
    filename: file.name,
    camera_id: cameraId.trim() || null,
  });
}

/** XMLHttpRequest because `fetch` cannot report how much of a body has been sent. */
function sendToBucket(
  ticket: UploadTicket,
  file: File,
  onProgress?: (fraction: number) => void,
): Promise<void> {
  const body = new FormData();
  for (const [name, value] of Object.entries(ticket.fields)) body.append(name, value);
  // S3 ignores every field after the file, so it goes last.
  body.append('file', file);
  return new Promise((resolve, reject) => {
    const http = new XMLHttpRequest();
    http.open('POST', ticket.url);
    http.upload.onprogress = (event) => {
      if (event.lengthComputable) onProgress?.(event.loaded / event.total);
    };
    http.onload = () => {
      if (http.status >= 200 && http.status < 300) return resolve();
      const tooLarge = http.responseText.includes('EntityTooLarge');
      reject(
        new ApiError(
          tooLarge
            ? 'This file is larger than the upload limit.'
            : 'Storage refused the upload. Try again.',
          http.status,
        ),
      );
    };
    http.onerror = () =>
      reject(new ApiError('The connection to storage was lost. Check your network and try again.', 0));
    http.send(body);
  });
}

function uploadToServer(file: File, cameraId: string, syncToCvat: boolean): Promise<Video> {
  const body = new FormData();
  body.append('file', file);
  if (cameraId.trim()) body.append('camera_id', cameraId.trim());
  if (syncToCvat) body.append('sync_to_cvat', 'true');
  return request<Video>('/videos', { method: 'POST', body });
}

export function runBatch(action: 'process' | 'annotate' | 'delete', videoIds: string[], modelId?: string) {
  return postJson<BatchResponse>(`/batch/${action}`, { video_ids: videoIds, model_id: modelId });
}

export function videoExportUrl(videoId: string, kind: ExportKind): string {
  return `/videos/${encodeURIComponent(videoId)}/exports/${kind}.csv`;
}

export function batchExportUrl(kind: ExportKind, videoIds?: string[]): string {
  return `/exports/batch.csv${toQuery({ kind, video_ids: videoIds })}`;
}

export function annotatedVideoUrl(videoId: string, annotatedAt: string, download = false): string {
  return `/videos/${encodeURIComponent(videoId)}/annotated-video${toQuery({
    v: annotatedAt,
    download: download || undefined,
  })}`;
}

export function sourceVideoUrl(videoId: string): string {
  return `/videos/${encodeURIComponent(videoId)}/source-video`;
}
