import { useQuery } from '@tanstack/react-query';

import type { Video } from '@/api/types';
import { EXPORT_KINDS, fetchSummary, videoExportUrl } from '@/api/videos';
import { AnchorButton } from '@/components/base/button';
import { PanelError, Skeleton } from '@/components/base/feedback';
import { Hint } from '@/components/base/popups';
import { basename, formatBytes, formatCount, formatPercent, formatSeconds } from '@/lib/format';

import styles from './detail.module.css';

export function SummaryTab({ video }: { video: Video }) {
  const summary = useQuery({
    queryKey: ['summary', video.id, video.latest_job?.id],
    queryFn: () => fetchSummary(video.id),
    enabled: video.processing_status === 'completed',
  });

  if (video.processing_status !== 'completed') {
    return (
      <div className={styles.panel}>
        <p className="note">
          Fish results appear here once processing completes. Nothing has been counted for this
          video yet.
        </p>
      </div>
    );
  }

  if (summary.isLoading) {
    return (
      <div className={styles.panel}>
        <div className={styles.figures}>
          {Array.from({ length: 4 }, (_, index) => (
            <div className={styles.figure} key={index}>
              <Skeleton width={70} height={28} />
              <Skeleton width={100} height={11} />
            </div>
          ))}
        </div>
      </div>
    );
  }

  if (summary.isError || !summary.data) {
    return (
      <div className={styles.panel}>
        <PanelError
          message={summary.error instanceof Error ? summary.error.message : 'Summary failed'}
          onRetry={() => void summary.refetch()}
        />
      </div>
    );
  }

  const data = summary.data;
  const job = video.latest_job;

  return (
    <div className={styles.panel}>
      <div className={styles.figures}>
        <Figure value={formatCount(data.fish_tracks)} label="Accepted fish" />
        <Figure value={formatCount(data.total_detections)} label="Detections" />
        <Figure value={formatPercent(data.mean_track_confidence, 1)} label="Average confidence" />
        <Figure value={formatSeconds(data.first_fish_timestamp_seconds)} label="First fish" />
      </div>

      <p className="note">
        Tracks are observations, not unique biological fish. Accepted totals include review
        decisions.
      </p>

      <div>
        <h3 className={styles.blockTitle}>Export</h3>
        <div className={styles.exportRow}>
          {EXPORT_KINDS.map(({ kind, label }) => (
            <AnchorButton key={kind} size="small" href={videoExportUrl(video.id, kind)}>
              {label} CSV
            </AnchorButton>
          ))}
        </div>
      </div>

      <details className="disclosure">
        <summary>Run and file details</summary>
        <dl className={styles.provenance}>
          <Provenance term="Last fish" value={formatSeconds(data.last_fish_timestamp_seconds)} />
          <Provenance term="Confidence threshold" value={data.confidence_threshold.toFixed(2)} />
          <Provenance term="File size" value={formatBytes(video.size_bytes)} />
          <Provenance term="Frame rate" value={video.fps ? `${video.fps.toFixed(2)} fps` : 'Unknown'} />
          <Provenance term="Processing pipeline" value={basename(data.pipeline_name)} full={data.pipeline_name} />
          <Provenance
            term="Model"
            value={[
              data.model_name,
              data.model_version?.match(/^[a-f0-9]{64}$/) ? data.model_version.slice(0, 12) : data.model_version,
            ].filter(Boolean).join(', ') || 'Unknown'}
            full={data.model_version ?? undefined}
          />
          <Provenance term="VIAME version" value={data.viame_version ?? 'Not reported'} />
          <Provenance term="Processing mode" value={job?.worker_mode ?? 'Unknown'} />
          <Provenance
            term="Run command SHA-256"
            value={job?.configuration.run_command_sha256?.slice(0, 12) ?? 'Not recorded'}
            full={job?.configuration.run_command_sha256 ?? undefined}
          />
          <Provenance
            term="Content SHA-256"
            value={video.content_sha256?.slice(0, 12) ?? 'Not recorded'}
            full={video.content_sha256 ?? undefined}
          />
        </dl>
      </details>
    </div>
  );
}

function Figure({ value, label }: { value: string; label: string }) {
  // "Not detected" is a fact, not a figure, so it does not take display size.
  const isNumber = /\d/.test(value);
  return (
    <div className={styles.figure}>
      <span className={styles.figureValue} data-absent={isNumber ? undefined : ''}>
        {value}
      </span>
      <span className={styles.figureLabel}>{label}</span>
    </div>
  );
}

function Provenance({ term, value, full }: { term: string; value: string; full?: string }) {
  const body = <dd className={styles.provenanceValue}>{value}</dd>;
  return (
    <div>
      <dt className={styles.provenanceTerm}>{term}</dt>
      {full ? <Hint content={full}>{body}</Hint> : body}
    </div>
  );
}
