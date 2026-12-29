/**
 * Who is signed in, as far as this tab knows.
 *
 * The session itself is an HttpOnly cookie that no script can read, so the server
 * is always the one to ask. Nothing here grants access; it only decides which
 * screen to draw.
 */

import { useQuery, type QueryClient } from '@tanstack/react-query';

import { fetchSession, type Session } from '@/api/auth';

export const SESSION_KEY = ['session'];

export function useSession() {
  return useQuery({ queryKey: SESSION_KEY, queryFn: fetchSession, staleTime: 60_000 });
}

/** Switch accounts. Everything cached belonged to whoever was here before. */
export function replaceSession(client: QueryClient, session: Session): void {
  client.removeQueries({ predicate: (query) => query.queryKey[0] !== SESSION_KEY[0] });
  client.setQueryData(SESSION_KEY, session);
}

/** Only ever return to a path of our own. */
export function safeNext(value: string | null): string {
  return value && /^\/(?![/\\])/.test(value) ? value : '/';
}
