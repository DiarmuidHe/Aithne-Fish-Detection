/**
 * The app is light only for now. The dark palette stays in the stylesheets, but
 * `data-theme="light"` in index.html keeps it off whatever the computer prefers.
 *
 * To offer dark again, set DARK_MODE_ENABLED to true and put "light dark" back in
 * index.html's color-scheme meta tag: the switch returns, following the system by
 * default with a manual override.
 */

import * as React from 'react';

import { MoonIcon, SunIcon } from '@/icons';
import { Segmented } from '@/components/base/controls';

export const DARK_MODE_ENABLED: boolean = false;

export type ThemeChoice = 'system' | 'light' | 'dark';

const STORAGE_KEY = 'theme';

function readStored(): ThemeChoice {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (raw === 'light' || raw === 'dark' || raw === 'system') return raw;
  } catch {
    // Storage can be refused; the system preference still applies.
  }
  return 'system';
}

function applyTheme(choice: ThemeChoice) {
  const root = document.documentElement;
  if (choice === 'system') root.removeAttribute('data-theme');
  else root.setAttribute('data-theme', choice);
}

/** Run once at startup: the switch itself is not on every page. */
export function initTheme() {
  if (DARK_MODE_ENABLED) applyTheme(readStored());
}

export function useTheme(): [ThemeChoice, (choice: ThemeChoice) => void] {
  const [choice, setChoice] = React.useState<ThemeChoice>(readStored);

  React.useEffect(() => {
    applyTheme(choice);
    try {
      window.localStorage.setItem(STORAGE_KEY, choice);
    } catch {
      // Nothing to do: the choice still applies for this session.
    }
  }, [choice]);

  return [choice, setChoice];
}

/** Renders nothing while dark mode is switched off. */
export function ThemeToggle() {
  return DARK_MODE_ENABLED ? <ThemeSwitch /> : null;
}

function ThemeSwitch() {
  const [choice, setChoice] = useTheme();
  return (
    <Segmented
      label="Colour theme"
      size="small"
      value={[choice]}
      onChange={(next) => setChoice((next[0] as ThemeChoice) ?? 'system')}
      options={[
        { value: 'system', label: 'Auto', title: 'Follow the system theme' },
        { value: 'light', label: <SunIcon />, title: 'Light theme' },
        { value: 'dark', label: <MoonIcon />, title: 'Dark theme' },
      ]}
    />
  );
}
