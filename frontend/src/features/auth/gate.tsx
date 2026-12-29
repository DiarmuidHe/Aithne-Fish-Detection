import * as React from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { Navigate, useLocation } from 'react-router';

import { onUnauthorized } from '@/api/client';
import { PanelError } from '@/components/base/feedback';
import { AppShell } from '@/components/layout/shell';
import { HomePage } from '@/features/home/home-page';

import { SESSION_KEY, useSession } from './session';
import styles from './auth.module.css';

/**
 * The application for someone signed in; the home page for everyone else.
 *
 * The API refuses every request without a session, so this is about showing the
 * right screen rather than about keeping anyone out.
 */
export function SessionGate() {
  const client = useQueryClient();
  const location = useLocation();
  const session = useSession();
  const userId = session.data?.user?.id;

  // A session can end under an open tab. Ask who is signed in rather than assume.
  React.useEffect(
    () =>
      onUnauthorized(() => {
        void client.invalidateQueries({ queryKey: SESSION_KEY }, { cancelRefetch: false });
      }),
    [client],
  );

  // Another tab may have signed in as somebody else; drop what this one cached.
  const shownFor = React.useRef(userId);
  if (userId && shownFor.current && shownFor.current !== userId) {
    client.removeQueries({ predicate: (query) => query.queryKey[0] !== SESSION_KEY[0] });
  }
  if (userId) shownFor.current = userId;

  if (session.data) {
    if (userId) return <AppShell key={userId} />;
    if (location.pathname === '/') return <HomePage />;
    const next = location.pathname + location.search;
    return <Navigate to={`/login?next=${encodeURIComponent(next)}`} replace />;
  }
  if (session.isError) {
    return (
      <div className={styles.centred}>
        <PanelError
          title="Aithne cannot reach its server"
          message={session.error instanceof Error ? session.error.message : 'Request failed'}
          onRetry={() => void session.refetch()}
        />
      </div>
    );
  }
  return null;
}
