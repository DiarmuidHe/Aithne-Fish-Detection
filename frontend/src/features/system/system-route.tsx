import { useQuery } from '@tanstack/react-query';

import { fetchCvatDevStatus } from '@/api/cvat';
import { fetchSystemStatus } from '@/api/system';
import { Button } from '@/components/base/button';
import {
  BRAND,
  MetricCard,
  MetricPlaceholder,
  MetricRow,
  Page,
  Panel,
  AppBarSlot,
} from '@/components/layout/shell';
import { PanelError, Skeleton, StatusText } from '@/components/base/feedback';
import { AithneMark, RefreshIcon } from '@/icons';
import { useConditionalPoll } from '@/hooks/use-poll';
import { formatClock, formatCount } from '@/lib/format';
import { DARK_MODE_ENABLED, ThemeToggle } from '@/components/layout/theme';

import styles from './system.module.css';

/*
 * Where the technical state of the stack lives, so the Overview can stay about
 * fish. Everything here comes from the one status endpoint the rail already
 * polls; this page just shows all of it instead of a summary line.
 */

export function SystemRoute() {
  const system = useQuery({
    queryKey: ['system-status'],
    queryFn: fetchSystemStatus,
    refetchInterval: useConditionalPoll(true) && 15_000,
  });
  const cvat = useQuery({ queryKey: ['cvat-dev-status'], queryFn: fetchCvatDevStatus });

  if (system.isLoading) {
    return (
      <Page>
        <MetricRow>
          {Array.from({ length: 4 }, (_, index) => (
            <MetricPlaceholder key={index} />
          ))}
        </MetricRow>
        <Skeleton height={180} radius={6} />
      </Page>
    );
  }

  if (system.isError || !system.data) {
    return (
      <Page>
        <PanelError
          title="System status is unavailable"
          message={system.error instanceof Error ? system.error.message : 'Request failed'}
          onRetry={() => void system.refetch()}
        />
      </Page>
    );
  }

  const status = system.data;
  const gpu = status.processing_mode === 'gpu';

  return (
    <Page>
      <AppBarSlot area="context">
        <span>{gpu ? 'VIAME GPU' : 'Mock processing'}</span>
      </AppBarSlot>
      <AppBarSlot area="actions">
        <Button size="small" onClick={() => void system.refetch()} disabled={system.isFetching}>
          <RefreshIcon />
          {system.isFetching ? 'Refreshing' : 'Refresh'}
        </Button>
      </AppBarSlot>

      <MetricRow>
        <MetricCard
          label="Queued"
          value={formatCount(status.queue.queued)}
          meta="Waiting for a worker"
          tone={status.queue.queued > 0 ? 'active' : undefined}
        />
        <MetricCard
          label="Processing"
          value={formatCount(status.queue.processing)}
          meta="Running now"
          tone={status.queue.processing > 0 ? 'active' : undefined}
        />
        <MetricCard
          label="Failed jobs"
          value={formatCount(status.queue.failed)}
          meta="Ended without tracks"
          tone={status.queue.failed > 0 ? 'failed' : undefined}
        />
        <MetricCard
          label="Workers"
          value={formatCount(status.worker.active_workers)}
          meta={`${formatCount(status.worker.current_jobs)} in hand`}
        />
      </MetricRow>

      <div className={styles.columns}>
          <ServiceRow
            name="Detection worker"
            ok={status.worker.available}
            message={status.worker.message}
            facts={[
              ['Mode', gpu ? 'VIAME GPU' : 'Mock'],
              ['Expected', status.worker.expected_mode],
              ['Attached', formatCount(status.worker.active_workers)],
              [
                'Other-mode workers',
                status.worker.other_mode_workers > 0
                  ? formatCount(status.worker.other_mode_workers)
                  : 'None',
              ],
              ['Last seen', formatClock(status.worker.last_seen_at)],
            ]}
          />
          {status.database.available ? null : (
            <ServiceRow name="Database" ok={false} message={status.database.message} facts={[]} />
          )}

        {DARK_MODE_ENABLED ? (
          <Panel title="Colour theme" note="Dark suits long sessions in a dim room. Auto follows your computer.">
            <ThemeToggle />
          </Panel>
        ) : null}
      </div>

      {status.ready ? null : (
        <Panel title="Bringing the stack back up">
          <p className="note">
            Nothing will process until a worker attaches. Start or restart the stack with:
          </p>
          <pre className={styles.command}>
            <code>{status.compose_command}</code>
          </pre>
        </Panel>
      )}

      {cvat.data?.enabled ? (
        <Panel title={cvat.data.configured ? 'CVAT video sync is ready' : 'CVAT needs credentials'}>
            <p className="note">
              New uploads can create CVAT tasks. Start VIAME processing from the video detail;
              its first results will appear in CVAT as suggestions for human review.
            </p>
            {cvat.data.public_url ? (
              <a href={cvat.data.public_url} target="_blank" rel="noopener noreferrer">
                Open CVAT
              </a>
            ) : null}
        </Panel>
      ) : null}

      {/* The one screen an operator opens to ask what this is, so it says. */}
      <div className={styles.about}>
        <AithneMark className={styles.aboutMark} />
        <p className="note">
          {BRAND} finds fish in underwater video and helps you review them. Detections come
          from {gpu ? 'VIAME running on the GPU' : 'the mock detector'}; every track on this
          stack is reviewed and confirmed by a person before it counts.
        </p>
      </div>
    </Page>
  );
}

function ServiceRow({
  name,
  ok,
  message,
  facts,
}: {
  name: string;
  ok: boolean;
  message: string;
  facts: [string, string][];
}) {
  return (
    <Panel title={name} action={ok ? null : <StatusText status="failed">Down</StatusText>}>
      {ok ? null : <p className="note">{message}</p>}
      {facts.length > 0 ? (
        <dl className={styles.facts}>
          {facts.map(([term, value]) => (
            <div className={styles.fact} key={term}>
              <dt className={styles.factTerm}>{term}</dt>
              <dd className={styles.factValue}>{value}</dd>
            </div>
          ))}
        </dl>
      ) : null}
    </Panel>
  );
}
