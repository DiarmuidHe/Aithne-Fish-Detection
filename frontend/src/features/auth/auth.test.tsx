import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { createMemoryRouter, RouterProvider } from 'react-router';
import { afterEach, expect, it, vi } from 'vitest';

import { SessionGate } from './gate';
import { LoginRoute } from './login-route';
import { replaceSession, safeNext } from './session';

vi.mock('@/components/layout/shell', () => ({ AppShell: () => <p>The application</p> }));

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });

function open(path: string, fetch: (url: string) => Response) {
  const mock = vi.fn(async (url: string) => fetch(url));
  vi.stubGlobal('fetch', mock);
  const router = createMemoryRouter(
    [
      { path: '/login', element: <LoginRoute /> },
      { path: '*', element: <SessionGate /> },
    ],
    { initialEntries: [path] },
  );
  render(
    <QueryClientProvider client={new QueryClient()}>
      <RouterProvider router={router} />
    </QueryClientProvider>,
  );
  return { mock, router };
}

afterEach(() => vi.unstubAllGlobals());

const signedOut = () => json({ user: null });

it('shows a visitor the home page and asks the API only who they are', async () => {
  const { mock } = open('/', signedOut);
  expect(await screen.findByRole('heading', { level: 1 })).toHaveTextContent('Find and count');
  expect(mock.mock.calls.map(([url]) => url)).toEqual(['/auth/me']);
});

it('sends a visitor to sign in, then on to the page they asked for', async () => {
  const { router } = open('/library?q=reef', (url) =>
    url === '/auth/login' ? json({ user: { id: '1', username: 'ann' } }) : signedOut(),
  );
  await userEvent.type(await screen.findByLabelText('Username'), 'ann');
  await userEvent.type(screen.getByLabelText('Password'), 'a long password');
  await userEvent.click(screen.getByRole('button', { name: 'Sign in' }));
  expect(await screen.findByText('The application')).toBeInTheDocument();
  expect(router.state.location.pathname + router.state.location.search).toBe('/library?q=reef');
});

it('says why a sign-in failed and clears the password', async () => {
  open('/login', (url) =>
    url === '/auth/login' ? json({ detail: 'The username or password is incorrect.' }, 401) : signedOut(),
  );
  await userEvent.type(await screen.findByLabelText('Username'), 'ann');
  await userEvent.type(screen.getByLabelText('Password'), 'wrong');
  await userEvent.click(screen.getByRole('button', { name: 'Sign in' }));
  expect(await screen.findByRole('alert')).toHaveTextContent('incorrect');
  expect(screen.getByLabelText('Password')).toHaveValue('');
});

it('drops everything cached for the previous account', () => {
  const client = new QueryClient();
  client.setQueryData(['videos'], ['private']);
  replaceSession(client, { user: null });
  expect(client.getQueryData(['videos'])).toBeUndefined();
});

it('only returns to paths on this site', () => {
  expect(safeNext('/library?q=a')).toBe('/library?q=a');
  for (const bad of ['https://evil.example', '//evil.example', '/\\evil.example', null]) {
    expect(safeNext(bad)).toBe('/');
  }
});
