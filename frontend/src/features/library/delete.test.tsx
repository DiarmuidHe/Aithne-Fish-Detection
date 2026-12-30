import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { createMemoryRouter, RouterProvider } from 'react-router';
import { afterEach, expect, it, vi } from 'vitest';

import { ToastProvider } from '@/components/base/toast';

import { LibraryRoute } from './library-route';

afterEach(() => vi.unstubAllGlobals());

function open(path: string) {
  // jsdom has none, and the checkboxes send one.
  vi.stubGlobal('PointerEvent', MouseEvent);
  let rows = ['a', 'b'].map((id) => ({
    id, original_filename: `${id}.mp4`, created_at: '2026-12-01T10:00:00Z',
    processing_status: 'uploaded', latest_job: null, species: [],
  }));
  const calls: string[] = [];
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    const method = init?.method ?? 'GET';
    if (method !== 'GET') calls.push(`${method} ${url}`);
    if (method === 'DELETE') {
      rows = rows.filter((row) => url !== `/videos/${row.id}`);
      return new Response(null, { status: 204 });
    }
    let body: unknown = {};
    if (url === '/batch/delete') {
      const ids: string[] = JSON.parse(String(init?.body)).video_ids;
      // One is refused, as a video that is being processed would be.
      rows = rows.filter((row) => row.id === 'b');
      body = { results: ids.map((id) => ({ video_id: id, ok: id !== 'b', error: 'Busy' })) };
    } else if (url.startsWith('/videos?')) body = rows;
    else if (url === '/videos/facets') {
      body = { cameras: [], species: [], status: {}, review_status: {}, total: rows.length };
    } else if (url.startsWith('/videos/')) body = rows.find((row) => url === `/videos/${row.id}`) ?? {};
    return new Response(JSON.stringify(body), { headers: { 'Content-Type': 'application/json' } });
  }));
  const router = createMemoryRouter(
    [{ path: '/library/:videoId?', element: <LibraryRoute /> }], { initialEntries: [path] });
  render(
    <QueryClientProvider client={new QueryClient()}>
      <ToastProvider><RouterProvider router={router} /></ToastProvider>
    </QueryClientProvider>,
  );
  return { calls, router };
}

it('deletes the open video only after asking, then closes it', async () => {
  const { calls, router } = open('/library/a');
  await userEvent.click(await screen.findByRole('button', { name: 'Delete' }));
  await userEvent.click(await screen.findByRole('button', { name: 'Cancel' }));
  expect(calls).toEqual([]);

  await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull());
  await userEvent.click(screen.getByRole('button', { name: 'Delete' }));
  await screen.findByRole('alertdialog', { name: 'Delete a.mp4?' });
  await userEvent.click(screen.getByRole('button', { name: 'Delete' }));
  await waitFor(() => expect(router.state.location.pathname).toBe('/library'));
  expect(calls).toEqual(['DELETE /videos/a']);
  await waitFor(() => expect(screen.queryByRole('link', { name: /a\.mp4/ })).toBeNull());
});

it('keeps a refused video selected after a bulk delete', async () => {
  const { calls } = open('/library');
  await userEvent.click(await screen.findByRole('checkbox', { name: 'Select a.mp4' }));
  await userEvent.click(screen.getByRole('checkbox', { name: 'Select b.mp4' }));
  await userEvent.click(screen.getByRole('button', { name: 'Delete' }));
  await screen.findByRole('alertdialog', { name: 'Delete 2 videos?' });
  await userEvent.click(screen.getByRole('button', { name: 'Delete' }));
  await screen.findByText('1 selected');
  expect(calls).toEqual(['POST /batch/delete']);
});
