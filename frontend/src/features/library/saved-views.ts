/**
 * Saved views: a name and the query string that produces the screen.
 *
 * Stored per account in this browser, because they are one operator's shortcuts
 * and their queries name that operator's cameras. Storage can be refused entirely, in which case the
 * built-ins still work and saving quietly does nothing.
 */

export interface SavedView {
  id: string;
  name: string;
  /** A library query string, without the leading `?`. */
  query: string;
  builtIn?: boolean;
}

const STORAGE_KEY = 'library-saved-views';

export const BUILT_IN_VIEWS: SavedView[] = [
  {
    id: 'builtin:needs-review',
    name: 'Needs review',
    // The three categories where a human decision changes the count.
    query: 'review=flagged&review=borderline&review=disputed&sort=review_status&order=desc',
    builtIn: true,
  },
  {
    id: 'builtin:failed-runs',
    name: 'Failed runs',
    query: 'status=failed',
    builtIn: true,
  },
  {
    id: 'builtin:ready-to-export',
    name: 'Ready to export',
    query: 'status=completed&review_status=complete&has=detections',
    builtIn: true,
  },
];

const keyFor = (owner: string) => `${STORAGE_KEY}:${owner}`;

function read(owner: string): SavedView[] {
  try {
    // Views saved before there were accounts go to the first one to look for them.
    const unowned = window.localStorage.getItem(STORAGE_KEY);
    if (unowned !== null) {
      if (window.localStorage.getItem(keyFor(owner)) === null) {
        window.localStorage.setItem(keyFor(owner), unowned);
      }
      window.localStorage.removeItem(STORAGE_KEY);
    }
    const raw = window.localStorage.getItem(keyFor(owner));
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(
      (view): view is SavedView =>
        typeof view?.id === 'string' &&
        typeof view?.name === 'string' &&
        typeof view?.query === 'string',
    );
  } catch {
    return [];
  }
}

function write(owner: string, views: SavedView[]): void {
  try {
    window.localStorage.setItem(keyFor(owner), JSON.stringify(views));
  } catch {
    // A browser can refuse storage; the current screen still works.
  }
}

export function loadSavedViews(owner: string): SavedView[] {
  return [...BUILT_IN_VIEWS, ...read(owner)];
}

export function saveView(owner: string, name: string, query: string): SavedView[] {
  const trimmed = name.trim();
  if (!trimmed) return loadSavedViews(owner);
  const existing = read(owner).filter((view) => view.name !== trimmed);
  write(owner, [...existing, { id: `view:${Date.now()}`, name: trimmed, query }]);
  return loadSavedViews(owner);
}

export function deleteView(owner: string, id: string): SavedView[] {
  write(owner, read(owner).filter((view) => view.id !== id));
  return loadSavedViews(owner);
}

/** Which view, if any, the current query string matches. Order-insensitive. */
export function matchView(views: SavedView[], query: string): SavedView | undefined {
  const normalise = (value: string) => {
    const params = [...new URLSearchParams(value).entries()]
      .filter(([key]) => key !== 'page')
      .map(([key, entry]) => `${key}=${entry}`)
      .sort();
    return params.join('&');
  };
  const target = normalise(query);
  return views.find((view) => normalise(view.query) === target);
}
