import { Link } from 'react-router';
import { useQuery } from '@tanstack/react-query';

import { fetchSystemStatus } from '@/api/system';
import { fetchFacets, fetchLibraryAnalytics, fetchVideos } from '@/api/videos';
import { LinkButton } from '@/components/base/button';
import { BarList } from '@/components/charts/bar-chart';
import {
  EmptyState,
  PanelError,
  Skeleton,
  SkeletonRows,
  StatusText,
} from '@/components/base/feedback';
import {
  AppBarSlot,
  MetricCard,
  MetricPlaceholder,
  MetricRow,
  Page,
  Panel,
} from '@/components/layout/shell';
import { useConditionalPoll } from '@/hooks/use-poll';
import { formatCount, formatDateTime, plural } from '@/lib/format';

import styles from './overview.module.css';

/*
 * The Overview answers one question: what is happening across the monitoring
 * operation right now. Four headline figures, what arrived last, how far review
 * has got, and where the fish are. Each number appears once.
 */

export function OverviewRoute() {
  const system = useQuery({ queryKey: ['system-status'], queryFn: fetchSystemStatus });
  const facets = useQuery({ queryKey: ['facets'], queryFn: fetchFacets });
  const analytics = useQuery({ queryKey: ['library-analytics'], queryFn: fetchLibraryAnalytics });

  const queueBusy = (system.data?.queue.queued ?? 0) + (system.data?.queue.processing ?? 0) > 0;
  const interval = useConditionalPoll(queueBusy);

  const recent = useQuery({
    queryKey: ['videos', 'recent'],
    queryFn: () => fetchVideos({ sort: 'created_at', order: 'desc', limit: 5 }),
    refetchInterval: interval,
  });

  const awaiting = facets.data?.review_status.awaiting ?? 0;
  const inProgress = facets.data?.review_status['in-progress'] ?? 0;
  const reviewed = facets.data?.review_status.complete ?? 0;
  const failed = facets.data?.status.failed ?? 0;
  const total = facets.data?.total ?? 0;
  const inFlight = (system.data?.queue.queued ?? 0) + (system.data?.queue.processing ?? 0);

  const acceptedFish = (analytics.data ?? []).reduce(
    (sum, row) => sum + row.accepted_fish_count,
    0,
  );

  return (
    <Page>
      <AppBarSlot area="actions">
        <LinkButton size="small" variant="primary" to="/review">
          Open review queue
        </LinkButton>
      </AppBarSlot>

      {facets.isLoading || system.isLoading ? (
        <MetricRow>
          {Array.from({ length: 4 }, (_, index) => (
            <MetricPlaceholder key={index} />
          ))}
        </MetricRow>
      ) : (
        <MetricRow>
          <MetricCard
            label="Recordings"
            value={formatCount(total)}
            meta="In your library"
            to="/library"
          />
          <MetricCard
            label="Confirmed fish"
            value={formatCount(acceptedFish)}
            meta="Accepted across the library"
          />
          <MetricCard
            label="Awaiting review"
            value={formatCount(awaiting)}
            meta={awaiting > 0 ? 'Recordings nobody has checked' : 'All caught up'}
            tone={awaiting > 0 ? 'flagged' : undefined}
            to="/library?review=unreviewed&sort=unreviewed&order=desc"
          />
          <MetricCard
            label="Processing"
            value={formatCount(inFlight)}
            meta={inFlight > 0 ? 'Queued or running' : 'Nothing queued'}
            tone={inFlight > 0 ? 'active' : undefined}
            to="/settings"
          />
        </MetricRow>
      )}

      {/* Only a failure interrupts; everything else has its own place on the page. */}
      {failed > 0 ? (
        <Link className={styles.attention} to="/library?status=failed">
          <span>{plural(failed, 'run')} failed and produced no tracks.</span>
          <span className={styles.attentionGo}>See failed runs</span>
        </Link>
      ) : null}

      <div className={styles.workspace}>
        <Panel
          title="Recent recordings"
          action={
            <LinkButton size="small" variant="quiet" to="/library">
              View all
            </LinkButton>
          }
        >
          {recent.isLoading ? (
            <SkeletonRows rows={5} height={64} lines={2} />
          ) : recent.isError ? (
            <PanelError
              message={recent.error instanceof Error ? recent.error.message : 'Request failed'}
              onRetry={() => void recent.refetch()}
            />
          ) : recent.data && recent.data.rows.length === 0 ? (
            <EmptyState
              title="Nothing uploaded yet"
              body="Upload an underwater recording to start. Uploading stores the file; you choose when processing runs."
              action={
                <LinkButton size="small" variant="primary" to="/library">
                  Go to recordings
                </LinkButton>
              }
            />
          ) : (
            <ul className={styles.recent}>
              {(recent.data?.rows ?? []).map((video, index) => (
                <li key={video.id} style={{ ['--i' as string]: index }}>
                  <Link className={styles.recentRow} to={`/library/${video.id}`}>
                    <span className={styles.recentText}>
                      <span className={styles.recentName}>{video.original_filename}</span>
                      <span className={styles.recentWhen}>{formatDateTime(video.created_at)}</span>
                    </span>
                    <span className={styles.recentCount}>
                      {video.processing_status === 'completed'
                        ? plural(video.accepted_track_count, 'fish')
                        : ''}
                    </span>
                    <StatusText status={video.processing_status} />
                  </Link>
                </li>
              ))}
            </ul>
          )}
        </Panel>

        <Panel title="Review progress">
            {facets.isLoading ? (
              <Skeleton height={120} />
            ) : (
              <ReviewProgress
                reviewed={reviewed}
                inProgress={inProgress}
                awaiting={awaiting}
                total={total}
              />
            )}
        </Panel>
      </div>

      {analytics.isError ? (
        <PanelError
          message={analytics.error instanceof Error ? analytics.error.message : 'Request failed'}
          onRetry={() => void analytics.refetch()}
        />
      ) : (
        <div className={styles.charts}>
          <Panel title="Most fish" note="Accepted fish tracks in each recording">
            {analytics.data ? (
              <BarList
                title=""
                valueLabel="fish"
                emptyMessage="No completed runs yet."
                limit={5}
                rows={[...analytics.data]
                  .sort((left, right) => right.accepted_fish_count - left.accepted_fish_count)
                  .map((row) => ({
                    label: row.filename,
                    value: row.accepted_fish_count,
                    to: `/library/${row.video_id}`,
                  }))}
              />
            ) : (
              <Skeleton height={180} />
            )}
          </Panel>
          <Panel title="Most detections" note="Every sighting of an accepted fish, frame by frame">
            {analytics.data ? (
              <BarList
                title=""
                valueLabel="detections"
                emptyMessage="No completed runs yet."
                limit={5}
                rows={[...analytics.data]
                  .sort((left, right) => right.accepted_detections - left.accepted_detections)
                  .map((row) => ({
                    label: row.filename,
                    value: row.accepted_detections,
                    to: `/library/${row.video_id}`,
                  }))}
              />
            ) : (
              <Skeleton height={180} />
            )}
          </Panel>
        </div>
      )}
    </Page>
  );
}

/**
 * The backlog as one bar in three parts, plus the numbers underneath. A ring
 * would say the same thing and be harder to read off.
 */
function ReviewProgress({
  reviewed,
  inProgress,
  awaiting,
  total,
}: {
  reviewed: number;
  inProgress: number;
  awaiting: number;
  total: number;
}) {
  const denominator = Math.max(1, total);
  const parts = [
    { key: 'complete', label: 'Reviewed', value: reviewed, to: '/library?review=done' },
    {
      key: 'in-progress',
      label: 'Part reviewed',
      value: inProgress,
      to: '/library?sort=review_status&order=desc',
    },
    { key: 'awaiting', label: 'Awaiting', value: awaiting, to: '/library?review=unreviewed' },
  ];

  return (
    <div className={styles.completion}>
      <p className={styles.completionHead}>
        <span className={styles.completionValue}>
          {total === 0 ? '—' : `${Math.round((reviewed / denominator) * 100)}%`}
        </span>
        <span className="note">fully reviewed</span>
      </p>

      <div
        className={styles.completionBar}
        role="img"
        aria-label={`${reviewed} reviewed, ${inProgress} part reviewed, ${awaiting} awaiting, of ${total} recordings`}
      >
        {parts.map((part) => (
          <span
            key={part.key}
            className={styles.completionSegment}
            data-part={part.key}
            style={{ width: `${(part.value / denominator) * 100}%` }}
          />
        ))}
      </div>

      <dl className={styles.completionKey}>
        {parts.map((part) => (
          <div className={styles.completionKeyItem} key={part.key}>
            <dt>
              <Link to={part.to} className={styles.completionKeyLink}>
                <span className={styles.completionSwatch} data-part={part.key} aria-hidden="true" />
                {part.label}
              </Link>
            </dt>
            <dd className={styles.completionKeyValue}>{formatCount(part.value)}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}
