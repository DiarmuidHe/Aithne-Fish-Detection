import * as React from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { useNavigate } from 'react-router';

import { changePassword, logout } from '@/api/auth';
import { Button } from '@/components/base/button';
import { TextField } from '@/components/base/controls';
import { ActionMenu, Modal } from '@/components/base/popups';
import { useToast } from '@/components/base/toast';
import { ChevronDownIcon } from '@/icons';

import { replaceSession, useSession } from './session';
import styles from './auth.module.css';

export function AccountMenu() {
  const client = useQueryClient();
  const navigate = useNavigate();
  const toast = useToast();
  const username = useSession().data?.user?.username;
  const [changing, setChanging] = React.useState(false);
  if (!username) return null;

  async function signOut() {
    try {
      await logout();
    } catch (failure) {
      // Never pretend: a failed sign-out leaves the session open.
      toast.add({
        type: 'error',
        title: 'You are still signed in',
        description: failure instanceof Error ? failure.message : 'The request failed',
      });
      return;
    }
    await navigate('/');
    replaceSession(client, { user: null });
  }

  return (
    <>
      <ActionMenu
        trigger={
          <Button variant="quiet" size="small" aria-label={`Account: ${username}`}>
            <span className={styles.username}>{username}</span>
            <ChevronDownIcon />
          </Button>
        }
        items={[
          { label: 'Change password', onSelect: () => setChanging(true) },
          { label: 'Sign out', onSelect: () => void signOut() },
        ]}
      />
      {changing ? <ChangePassword username={username} onClose={() => setChanging(false)} /> : null}
    </>
  );
}

function ChangePassword({ username, onClose }: { username: string; onClose: () => void }) {
  const toast = useToast();
  const formId = React.useId();
  const [current, setCurrent] = React.useState('');
  const [next, setNext] = React.useState('');
  const [repeat, setRepeat] = React.useState('');
  const [error, setError] = React.useState<string | null>(null);
  const [busy, setBusy] = React.useState(false);

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    if (next !== repeat) {
      setError('The two new passwords differ.');
      return;
    }
    setBusy(true);
    setError(null);
    try {
      await changePassword(current, next);
      toast.add({ title: 'Password changed', description: 'Other devices were signed out.' });
      onClose();
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : 'The request failed');
      setBusy(false);
    }
  }

  return (
    <Modal
      open
      narrow
      onOpenChange={(open) => (open ? undefined : onClose())}
      title="Change password"
      description="This signs you out on every other device."
      footer={
        <>
          <Button onClick={onClose}>Cancel</Button>
          <Button type="submit" form={formId} variant="primary" disabled={busy}>
            Change password
          </Button>
        </>
      }
    >
      <form id={formId} className={styles.fields} onSubmit={(event) => void submit(event)}>
        {/* Lets a password manager file the new password under the right account. */}
        <input type="text" name="username" autoComplete="username" value={username} readOnly hidden />
        <TextField label="Current password" type="password" autoComplete="current-password"
          required maxLength={256} value={current} onChange={setCurrent} />
        <TextField label="New password" type="password" autoComplete="new-password"
          description="At least 12 characters. A few unrelated words work well."
          required maxLength={256} value={next} onChange={setNext} />
        <TextField label="Repeat the new password" type="password" autoComplete="new-password"
          required maxLength={256} value={repeat} onChange={setRepeat} />
        {error ? (
          <p role="alert" className={styles.error}>
            {error}
          </p>
        ) : null}
      </form>
    </Modal>
  );
}
