import { afterEach, expect, it, vi } from 'vitest';

import { generateFishClips, isAnnotating } from './videos';

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

function answers(...states: (string | null)[]) {
  const fetched = vi.fn();
  states.forEach((state, index) =>
    fetched.mockResolvedValueOnce(
      new Response(JSON.stringify(Array(index).fill({})), {
        headers: state ? { 'X-Clips-State': state } : {},
      }),
    ),
  );
  vi.stubGlobal('fetch', fetched);
  vi.useFakeTimers();
  return fetched;
}

it('waits for clips that are cut in the background', async () => {
  const fetched = answers('cutting', 'cutting', null);
  const clips = generateFishClips('one');
  await vi.advanceTimersByTimeAsync(20_000);
  expect(await clips).toHaveLength(2);
  expect(fetched.mock.calls.map(([, init]) => init?.method)).toEqual(['POST', undefined, undefined]);
});

it('says when background clips failed', async () => {
  answers('cutting', 'failed');
  const clips = expect(generateFishClips('one')).rejects.toThrow('Only 1 clips could be cut');
  await vi.advanceTimersByTimeAsync(20_000);
  await clips;
});

it('knows which videos are still being drawn', () => {
  expect(isAnnotating({ annotation_state: 'joining' })).toBe(true);
  expect(isAnnotating({ annotation_state: 'failed' })).toBe(false);
});
