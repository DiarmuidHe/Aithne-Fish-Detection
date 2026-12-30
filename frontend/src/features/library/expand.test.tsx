import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { createMemoryRouter, RouterProvider } from 'react-router';
import { afterEach, expect, it, vi } from 'vitest';

import { ToastProvider } from '@/components/base/toast';

import { LibraryRoute } from './library-route';

afterEach(() => vi.unstubAllGlobals());

it('expands a recording, restores the list, and forgets it on close', async () => {
  const video = {
    id: 'v1', original_filename: 'reef.mp4', created_at: '2026-12-01T10:00:00Z',
    processing_status: 'uploaded', latest_job: null, species: [],
  };
  vi.stubGlobal('fetch', vi.fn(async (url: string) => {
    const body = url.startsWith('/videos/v1') ? video : url.startsWith('/videos?') ? []
      : url === '/videos/facets' ? { cameras: [], species: [], status: {}, review_status: {}, total: 1 } : {};
    return new Response(JSON.stringify(body), { headers: { 'Content-Type': 'application/json' } });
  }));
  const router = createMemoryRouter(
    [{ path: '/library/:videoId?', element: <LibraryRoute /> }],
    { initialEntries: ['/library/v1?tab=summary'] },
  );
  render(
    <QueryClientProvider client={new QueryClient()}>
      <ToastProvider>
        <RouterProvider router={router} />
      </ToastProvider>
    </QueryClientProvider>,
  );

  await userEvent.click(await screen.findByRole('button', { name: 'Expand to full page' }));
  const exit = await screen.findByRole('button', { name: 'Exit full page' });
  expect(router.state.location.search).toBe('?tab=summary&expanded=1');
  await userEvent.click(exit);

  await userEvent.click(await screen.findByRole('button', { name: 'Expand to full page' }));
  await screen.findByRole('button', { name: 'Exit full page' });
  await userEvent.click(screen.getByRole('button', { name: 'Close this video' }));
  await waitFor(() =>
    expect(router.state.location.pathname + router.state.location.search).toBe(
      '/library?tab=summary',
    ),
  );
});
