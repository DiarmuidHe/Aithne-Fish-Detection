import * as React from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { Link, Navigate, useSearchParams } from 'react-router';

import { login } from '@/api/auth';
import { Button } from '@/components/base/button';
import { TextField } from '@/components/base/controls';
import { ThemeToggle } from '@/components/layout/theme';
import { AithneMark } from '@/icons';

import { replaceSession, safeNext, useSession } from './session';
import styles from './auth.module.css';

export function LoginRoute() {
  const client = useQueryClient();
  const session = useSession();
  const [params] = useSearchParams();
  const [username, setUsername] = React.useState('');
  const [password, setPassword] = React.useState('');
  const [error, setError] = React.useState<string | null>(null);
  const [busy, setBusy] = React.useState(false);

  React.useEffect(() => {
    document.title = 'Sign in – Aithne';
  }, []);

  if (session.data?.user) return <Navigate to={safeNext(params.get('next'))} replace />;

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      replaceSession(client, await login(username, password));
    } catch (failure) {
      setPassword('');
      setError(failure instanceof Error ? failure.message : 'Sign-in failed');
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className={styles.page}>
      <header className={styles.bar}>
        <Link to="/" className={styles.brand}>
          <AithneMark />
          Aithne
        </Link>
        <ThemeToggle />
      </header>
      <main className={styles.centred}>
        <form className={styles.form} onSubmit={(event) => void submit(event)}>
          <h1>Sign in</h1>
          {params.get('next') ? <p className="note">Sign in to open that page.</p> : null}
          <TextField
            label="Username"
            name="username"
            autoComplete="username"
            autoFocus
            required
            maxLength={128}
            value={username}
            onChange={setUsername}
          />
          <TextField
            label="Password"
            name="password"
            type="password"
            autoComplete="current-password"
            required
            maxLength={256}
            value={password}
            onChange={setPassword}
          />
          {error ? (
            <p role="alert" className={styles.error}>
              {error}
            </p>
          ) : null}
          <Button type="submit" variant="primary" disabled={busy}>
            {busy ? 'Signing in…' : 'Sign in'}
          </Button>
          <p className="note">Accounts are set up by whoever runs this Aithne server.</p>
        </form>
      </main>
    </div>
  );
}
