import { afterEach, expect, it, vi } from 'vitest';

import { uploadVideo } from '@/api/videos';

import { clock, refusal } from './upload-limits';

const limits = {
  direct: true,
  max_bytes: 2 * 1024 ** 3,
  max_duration_seconds: 600,
  extensions: ['.mp4'],
};
const file = new File(['video'], 'reef.mp4', { type: 'video/mp4' });
const json = (body: unknown) => new Response(JSON.stringify(body), { status: 200 });

afterEach(() => vi.unstubAllGlobals());

it('explains which limit a file breaks before it is uploaded', () => {
  expect(refusal(file, 754, limits)).toContain('12:34 long. The limit is 10:00');
  expect(refusal(file, 600.4, limits)).toBeNull();
  expect(refusal(file, null, limits)).toBeNull();
  expect(refusal(file, 9999, { ...limits, max_duration_seconds: null })).toBeNull();
  expect(refusal({ size: 3 * 1024 ** 3 } as File, 1, limits)).toContain('3 GB. The limit is 2 GB');
  expect(clock(3661)).toBe('1:01:01');
});

function stubBucket(status: number, responseText = '') {
  const sent: { url?: string; body?: FormData } = {};
  class FakeRequest {
    upload: { onprogress?: (event: object) => void } = {};
    status = status;
    responseText = responseText;
    onload?: () => void;
    open(_method: string, url: string) {
      sent.url = url;
    }
    send(body: FormData) {
      sent.body = body;
      this.upload.onprogress?.({ lengthComputable: true, loaded: 1, total: 2 });
      this.onload?.();
    }
  }
  vi.stubGlobal('XMLHttpRequest', FakeRequest);
  return sent;
}

function stubApi(direct: boolean) {
  const mock = vi.fn(async (url: string, init?: RequestInit) => {
    void init;
    if (url === '/videos/upload-options') return json({ ...limits, direct });
    if (url === '/videos/uploads')
      return json({ upload_id: 'u1', url: 'https://bucket/', fields: { key: 'k' }, expires_in: 60 });
    return json({ id: 'v1' });
  });
  vi.stubGlobal('fetch', mock);
  return mock;
}

it('sends the file to the bucket, then asks the server to check it', async () => {
  const api = stubApi(true);
  const sent = stubBucket(204);
  const progress = vi.fn();
  expect((await uploadVideo(file, ' Pier ', false, progress)).id).toBe('v1');
  expect(sent.url).toBe('https://bucket/');
  // S3 ignores anything that follows the file.
  expect([...(sent.body as FormData).keys()]).toEqual(['key', 'file']);
  expect(progress).toHaveBeenCalledWith(0.5);
  expect(api.mock.calls.map(([url]) => url)).toEqual([
    '/videos/upload-options',
    '/videos/uploads',
    '/videos/uploads/u1/complete',
  ]);
  expect(JSON.parse(String(api.mock.calls[2]?.[1]?.body))).toEqual({
    filename: 'reef.mp4',
    camera_id: 'Pier',
  });
});

it('says so when storage refuses the file, and registers nothing', async () => {
  const api = stubApi(true);
  stubBucket(400, '<Code>EntityTooLarge</Code>');
  await expect(uploadVideo(file, '')).rejects.toThrow('larger than the upload limit');
  expect(api).toHaveBeenCalledTimes(2);
});

it('still uploads to the server when files are kept there', async () => {
  const api = stubApi(false);
  await uploadVideo(file, '');
  expect(api.mock.calls.map(([url]) => url)).toEqual(['/videos/upload-options', '/videos']);
});
